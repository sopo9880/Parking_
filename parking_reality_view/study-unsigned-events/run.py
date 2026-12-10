"""Run and seal the new event engine, with no access to scoring files."""
import argparse
from pathlib import Path

from engine import Episodes, correction_kind
from source import CLOCK, Source, digest, read, same_camera_path, save

HERE = Path(__file__).resolve().parent


def baseline_audit(src, prior):
    state = prior["state"]
    applied = [r for r in state["F"] if r["parent"] is None]
    corrections = []
    for row in state["F"]:
        if row["parent"] is None:
            continue
        old = next(r for r in applied if r["candidate"]==row["parent"])
        entry = src.candidates[old["candidate"]]
        key = row["witness_path_id"]
        fps, index = map(int,key.split(":"))
        avail = src.graphs[fps][index]["available_s"]
        adjustments = {"published":old["t"],"correction":row["t"],"last_pixel":row["seen"],
                       "link_available":avail,"timing":correction_kind(row["seen"],old["t"]),
                       "all_evidence_available_by_correction":max(row["seen"],avail)<=row["t"],
                       "link_available_at_original_decision":avail<=old["t"],
                       "shared_detector_observations":same_camera_path(
                           src.prefix(entry["path_id"],row["t"]),src.prefix(key,row["t"]))}
        corrections.append(adjustments)

    def opposite_pairs(rows):
        pairs=[]
        for i,one in enumerate(rows):
            for two in rows[i+1:]:
                if one["sign"]==two["sign"]:
                    continue
                if one["camera"]==two["camera"] and same_camera_path(
                     src.prefix(one["path_id"],1230),src.prefix(two["path_id"],1230))>=2:
                    pairs.append([one["id"],two["id"]])
        return pairs

    found = [src.candidates[key] for key in state["adjudications"]]
    accepted = [src.candidates[row["candidate"]] for row in applied]
    return {"prior_discovery":len(found),"prior_applied":len(accepted),
            "opposite_shared_paths_discovered":opposite_pairs(found),
            "opposite_shared_paths_applied":opposite_pairs(accepted),
            "prior_corrections":corrections}


def run(root, previous, out, stop_after=None):
    oldfile=previous/"inference-local.json"
    densefile=previous/"dense-packets-local.json"
    seal=read(previous/"seal.json")
    if seal["sha256"]!=digest(oldfile) or seal["dense_sha256"]!=digest(densefile):
        raise ValueError("The archived baseline or dense observations changed")
    prior=read(oldfile)
    src=Source(root)
    if src.fingerprint!=prior["config"]["input"]:
        raise ValueError("Current paths or pixels differ from the sealed baseline input")
    config={"input":src.fingerprint,"sealed_baseline":seal["sha256"],"dense":seal["dense_sha256"],
            "code":{n:digest(HERE/n) for n in ("run.py","engine.py","protocol.json")}}
    cfg=read(HERE/"protocol.json")
    dense=read(densefile)
    if dense["config"]!=prior["config"]:
        raise ValueError("Motion packets use another sealed source")
    for fps in (2,5):
        if sum(r["top_left"]["frames"] for r in dense["fps"][str(fps)].values())!=1230*fps+1:
            raise ValueError("Incomplete dense observations")
    signal={t:{cam:{"active_frames":sum(dense["fps"][str(f)][str(t)][cam]["active_frames"]
                                         for f in (2,5))}
                      for cam in dense["fps"]["5"][str(t)]} for t in CLOCK}
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=out/"checkpoint.json"
    saved=read(checkpoint) if checkpoint.exists() else None
    if saved and saved["config"]!=config:
        raise ValueError("Wrong checkpoint inputs or engine")
    engine=Episodes(src,signal,cfg,saved["state"] if saved else None)
    for t in CLOCK:
        if t<=engine.state["cursor"]:
            continue
        engine.step(t)
        save(checkpoint,{"state":engine.state,"config":config})
        if t%180==0 or t==1230:
            print(t,{k:len(engine.state[k]) for k in "GHI"},flush=True)
        if t==stop_after and t<1230:
            return
    target=out/"inference-local.json"
    save(target,{"state":engine.state,"baseline":prior["state"]["F"],
                 "baseline_audit":baseline_audit(src,prior),"config":config})
    save(out/"seal.json",{"sha256":digest(target)})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","previous","out"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--stop-after",type=int)
    run(**vars(cli.parse_args()))
