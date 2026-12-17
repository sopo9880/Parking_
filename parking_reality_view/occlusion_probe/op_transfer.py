"""Additional, previously unused PKLot time blocks. Keep all image and row data local."""
from hashlib import sha256
from collections import Counter
from op_inputs import (OUT, VR, HERE, ROOT, PINS, STORE, config, cm, check, read, save, sha, lock,
                       restore, os, candidates, np)
from op_predict import evidence
from op_core import boxes
from fusion import static
from companion import companion
from perturb import WEIGHTS, SPLIT
from settings_local import ROOT as PK, pixel_id, pixels
import pklot

os.environ["YOLO_CONFIG_DIR"] = str(OUT / "settings")
FIELDS = ("key","filename","sha","pixel")
FLOORS = dict(B_NMS=.25, A=.25, I=.25, A_low=.05, I_low=.05)


def cfg():
    c = config("transfer")
    for p,h in WEIGHTS.values():
        check(p,h)
    check(pklot.SPLIT_LOCK, SPLIT)
    check(STORE/"training/I/result.json","caea9915a714f02c45f1bc8504de47c093accee842327f562173d21d929b7714")
    c.update(extra={k:h for k,(_,h) in WEIGHTS.items()}, floors=FLOORS, pk=SPLIT,
             script=sha(HERE/"op_transfer.py"), protocol=sha(HERE/"TRANSFER_ko.md"),
             pklot=sha(ROOT/"parking_detector/pklot.py"),
             ref=sha(ROOT/"parking_detector/scale_predict.py"))
    return c


def prior():
    lockfile = read(check(VR/"pk.seal.json", PINS["pk"]))
    old = pklot.load()[0] + read(check(VR/"heldback.json",lockfile["outputs"]["heldback.json"]))
    old += [v for v in cm("selection") if v["group"] == "fresh"]
    assert len(old) == 1584
    return old


def select():
    old = prior()
    known = {k:{r[k] for r in old} for k in FIELDS}
    chosen = []
    for s in pklot.PK_SOURCES:
        cutoff = max((v["day"] for v in old if v["source"]==s and v.get("split")=="train"), default="")
        eligible = sorted((v for v in pklot.metadata(s) if pklot.day(v) > cutoff),
                          key=lambda r:(r["date"],r["time"],r["id"]))
        starts = sorted(range(len(eligible)-3),
                        key=lambda j:sha256(f"OP01-T/{s}/{eligible[j]['id']}".encode()).digest())
        used = 0
        for j in starts:
            group = eligible[j:j+4]
            if group[-1]["date"] != group[0]["date"]:
                continue
            if any(str(v["id"]) in known["key"] or v["file_name"] in known["filename"] for v in group):
                continue
            new = []
            for index, v in enumerate(group):
                raw = (PK/v["file_name"]).read_bytes()
                p = dict(source=s, key=str(v["id"]), filename=v["file_name"], sha=sha256(raw).hexdigest(),
                         pixel=pixel_id(pixels(raw)), block=used, index=index, day=pklot.day(v))
                if any(p[k] in known[k] for k in FIELDS):
                    break
                new.append(p)
            if len(new)!=4 or any(len({v[k] for v in new}) != 4 for k in FIELDS):
                continue
            chosen.extend(new)
            for k in FIELDS:
                known[k].update(v[k] for v in new)
            used += 1
            if used == 12:
                break
        assert used == 12
    return chosen


def images(selection):
    for r in selection:
        im = pixels(check(PK/r["filename"],r["sha"]).read_bytes())
        assert pixel_id(im) == r["pixel"]
        yield im


def frozen():
    path,stamp = OUT/"transfer.json",OUT/"transfer.seal.json"
    if not restore(stamp,[path,OUT/"hold.json"],cfg()):
        raise RuntimeError("Run the transfer inference first")
    return read(path)


def run():
    import torch
    import ultralytics
    from direct import RFDirect, YOLO_PARAMS
    from scale_predict import detector
    torch.set_num_threads(2)
    c = cfg()
    path,stamp,held = OUT/"transfer.json",OUT/"transfer.seal.json",OUT/"hold.json"
    if restore(stamp,[path,held],c):
        print("Transfer verified, skipping",flush=True)
        return
    rows = select()
    assert len(rows)==144
    print("Previously unused PKLot panels",len(rows),flush=True)
    model_cfg = dict(c, pixels=save(held,rows), torch=str(torch.__version__),
                     ultralytics=ultralytics.__version__)
    outputs = {}
    with torch.inference_mode():
        for name, conf in FLOORS.items():
            model = name.replace("_low","")
            cache, seal = (OUT/("t_"+name+suffix) for suffix in (".json",".seal.json"))
            if not restore(seal,[cache],model_cfg):
                net, spec = detector(model)
                assert spec["sha"] == WEIGHTS[model][1]
                detections = []
                for im in images(rows):
                    result = net.predict(im,classes=spec["classes"],**dict(YOLO_PARAMS,conf=conf))[0]
                    assert net.predictor.model.fp16 and not net.predictor.model.end2end
                    detections.append(result.boxes.data.cpu().numpy().astype(float))
                del result,net
                save(cache,detections)
                lock(seal,[cache],model_cfg,n=len(rows))
            print(name,"sealed",flush=True)
            outputs[name] = read(cache)
        rf = RFDirect("C960")
        out, stats = [], Counter()
        for index,(r,im) in enumerate(zip(rows,images(rows),strict=True)):
            base, a, i, al, il = [boxes(outputs[m][index]) for m in FLOORS]
            other = static(base,a,i)
            n = len(base)
            ads = candidates(base,[],companion(base,al,il),other["J"][n:],other["A+"][n:])
            stats.update(v["tag"] for v in ads)
            rec = dict(**r,base=base,u=base,offers=ads)
            out.append(evidence(rf,rec,im))
        save(path,out)
        lock(stamp,[path,held],c,n=len(out),offers=stats,versions=model_cfg["torch"]+" / "+model_cfg["ultralytics"])
        print("Transfer predictions sealed",len(out),stats,flush=True)


if __name__ == "__main__":
    run()
