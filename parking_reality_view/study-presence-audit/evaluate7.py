"""Compare sealed ledgers and publish anonymized event and interval audits."""
import argparse
from collections import Counter
import json
from pathlib import Path

from run7 import BASE
from source import read, save, digest
from packet_engine import WIDTH, HEIGHT
from assess import unique_direction_matches
from evaluate import TIMES, aligned_truth, counts, restore, stats, window_match


def classify(row,moves,balanced):
    if row["delta"]==-1:
        return "DEBIT_IN_PAIRED_PRESENCE" if balanced else "DIRECTIONAL_DEBIT_UNVERIFIED"
    if balanced:
        return "PAIRED_WITH_DEBIT"
    if any(m["outward"] is not None and not m["K_debit_proposed"] for m in moves):
        return "OUTWARD_WITNESS_WITHOUT_DEBIT_UNVERIFIED"
    if any(m["last_observation"]>row["t"] for m in moves):
        return "LATER_OBSERVED_OR_PARKED"
    return "INSUFFICIENT_VISUAL_CONTINUITY"


def public_audit(cut):
    cases={}
    for i,row in enumerate(cut["D"],1):
        data=cut["D_presence_records"][row["presence"]]
        moves=data["movements"]
        original=next(x for x in moves if x["move"]==row["proposal_path"])
        confirmed=[g for g in original["confirmed_paths"] if g["clock"]<=cut["at"]]
        x,y,r,b=original["first_box"]
        x_sector=min(2,max(0,int(3*(x+r)/2/WIDTH)))
        y_sector=min(2,max(0,int(3*(y+b)/2/HEIGHT)))
        dx,dy=original["last_direction_xy"]
        movement=("-x" if dx<0 else "+x") if abs(dx)>abs(dy) else ("-y" if dy<0 else "+y")
        cases[row["txn"]]={"case":i,"origin_image_sector_3x3":[x_sector+1,y_sector+1],
            "last_path_dominant_screen_direction":movement,"delta":row["delta"],"decision_s":row["t"],"camera":original["camera"],
            "observed_detector_at_s":original["first_pixel"],"initial_chain":original["initial_chain"],
            "origin_state":data["origin_state"],"proposal_reason":row["reason"],
            "same_presence_move_count":len(moves),"stationary_before_s":original["prior_stationary_s"],
            "outward_seen_in_any_linked_move":any(m["outward"] is not None for m in moves),
            "last_observation_s":data["last_observation"],"cross_camera_hypothesis":any(m["other_camera_candidate"] for m in moves),
            "K_debit_proposal":any(m["K_debit_proposed"] for m in moves),
            "K_exit_branches":sorted({m["K_last_exit_branch"] for m in moves if m["K_last_exit_branch"]}),
            "confirmation_records":len(confirmed),"presence_balance":data["balance"],
            "assessment":classify(row,moves,data["balance"]==0),"true_vehicle_identity":None}
    open_rows=[]
    for i,row in enumerate(cut["B"],1):
        if row["delta"]!=1 or row["accounting_balance_for_B_episode"]!=1:
            continue
        d_cases=[cases[r["txn"]]["case"] for r in cut["D"] if r["presence"]==row["D_presence"]]
        open_rows.append({"original_B_case":i,"outward_observed":row["outward_observed"],
                          "D_cases":d_cases,"D_disposition":row["D_disposition"],
                          "D_presence_balance":row["D_presence_balance"]})
    return cases,open_rows


def verify_ledger(rows,end):
    debits=set()
    for r in rows:
        if r["t"]>end or r["seen"]>r["t"] or r["path_available"]>r["t"]:
            raise ValueError("Future evidence entered a decision")
        if r["delta"]==1:
            debits.discard(r["presence"])
        elif r["presence"] in debits:
            raise ValueError("The same presence was decremented twice")
        else:
            debits.add(r["presence"])


def run(out,root,history,public):
    path=out/"inference-local.json"
    seal=read(out/"seal.json")
    if digest(path)!=seal["sha256"]:
        raise ValueError("Run must be sealed before Work and history are opened")
    data=read(path)
    cut=data["cut_180"]
    entire=data["entire"]
    for k in "DF":
        verify_ledger(entire[k],1230)
        if [r for r in entire[k] if r["t"]<=180]!=cut[k]:
            raise ValueError("Early ledger differs from the whole-run prefix")
    work,corrections,_=restore(root)
    truth=aligned_truth(history,TIMES)
    prediction={k:counts(entire[k]) for k in "DF"}
    prediction["Work"]=counts(work+corrections)
    windows={}
    for name,a,b in (("first_180",1,19),("after_180",19,len(TIMES)),("full",1,len(TIMES))):
        windows[name]={}
        reference=[r for r in work if TIMES[a-1]<r["t"]<=TIMES[b-1]]
        directions=unique_direction_matches(data["direction_schedule"],reference)
        for k,series in prediction.items():
            if k in "DF":
                proposals=[r for r in entire[k] if TIMES[a-1]<r["t"]<=TIMES[b-1]]
                hits=window_match(reference,proposals)
            else:
                hits=None
                proposals=[]
            windows[name][k]={"unique":stats(series[:b],truth["unique"][:b],a),
                              "occupied":stats(series[:b],truth["occupied"][:b],a),
                              "on_time_direction":directions if k in "DF" else None,
                              "work_events":len(reference),
                              "work_matches":len(hits) if hits is not None else None,
                              "unmatched":len(proposals)-len(hits) if hits is not None else None,
                              "increases":sum(r["delta"]==1 for r in proposals),
                              "decreases":sum(r["delta"]==-1 for r in proposals),
                              "end_count":series[b-1]}
    cases,open_rows=public_audit(cut)
    intervals=[]
    for i in range(1,19):
        if truth["unique"][i]!=truth["unique"][i-1] or prediction["D"][i]==prediction["D"][i-1]:
            continue
        a,b=TIMES[i-1:i+1]
        involved=[cases[r["txn"]] for r in cut["D"] if a<r["t"]<=b]
        intervals.append({"window_s":[a,b],"historical_net":0,"D_net":prediction["D"][i]-prediction["D"][i-1],
                          "F_net":prediction["F"][i]-prediction["F"][i-1],
                          "case_numbers":[c["case"] for c in involved],
                          "audit_reasons":[c["assessment"] for c in involved]})
    result={"windows":windows,"D_signed_audit_180":list(cases.values()),"B_open_increase_mapping_180":open_rows,
            "unchanged_historical_windows_changed_by_D":intervals,
            "followup_180":dict(Counter(r["reason"] for r in cut["F_followup"])),
            "followup_full":dict(Counter(r["reason"] for r in entire["F_followup"])),
            "extra_debits":[{k:r[k] for k in ("t","seen","path_available","reason")}
                            for r in entire["F"] if r["reason"]=="PROVISIONAL_DEBIT_EXTENDED_OUTWARD_EDGE"],
            "elapsed_s":seal["elapsed_s"],"identity_and_facility_boundary_validated":None}
    public.mkdir(parents=True,exist_ok=True)
    (public/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    save(out/"evaluation-local.json",{"history":truth,"predictions":prediction,"public_metrics":result})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    expected=np.array(truth["unique"])
    minutes=np.array(TIMES)/60
    ax[0].step(minutes,expected,where="post",color="#18191a",label="Historical unique")
    for k,color,style in (("D","#286381","-"),("F","#b96542","--"),("Work","#6a5885",":")):
        ax[0].step(minutes,prediction[k],where="post",label=k,color=color,linestyle=style)
        ax[1].plot(minutes,np.cumsum(np.abs(np.array(prediction[k])-expected)),label=k,color=color,linestyle=style)
    for panel,title,y in zip(ax,("Vehicle count","Cumulative absolute error"),("Vehicles","Vehicle-samples"),strict=True):
        panel.axvline(3,color="#999",alpha=.6)
        panel.set(title=title,xlabel="Minutes",ylabel=y)
        panel.grid(axis="y",alpha=.2)
        panel.legend(frameon=False)
        panel.spines[["top","right"]].set_visible(False)
    fig.savefig(public/"comparison.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("out","root","history","public"):
        cli.add_argument(name,type=Path)
    run(**vars(cli.parse_args()))
