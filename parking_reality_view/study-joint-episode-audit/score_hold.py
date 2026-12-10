"""Evaluate a sealed local-ambiguity replay without feeding it Work labels."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_joint import aligned_truth,counts,stats,window_match,restore,TIMES
from source import digest,read


def run(root,replay,trial,history,public):
    a=replay/"observations-local.json"
    b=trial/"comparison-local.json"
    if any(digest(x)!=read(x.parent/"seal.json")["sha256"] for x in (a,b)):
        raise ValueError("Evaluate only sealed input and output")
    data=read(a)
    proposal=read(b)
    if proposal["input_seal"]!=digest(a):
        raise ValueError("Comparison was created with a different observation feed")
    work,cancels,_=restore(root)
    work=[r for r in work if r["t"]<=180]
    n=TIMES.index(180)+1
    expected=aligned_truth(history,TIMES)["unique"][:n]
    ledgers={"D":[r for key,p in data["snapshots"].items() if int(key)<=180 for r in p["D_decisions"]],
             "Held":proposal["new_ledger"]}
    result={}
    series={}
    for k,events in ledgers.items():
        seq=counts(events)[:n]
        series[k]=seq
        matches=window_match(work,events)
        result[k]={"historical_unique":stats(seq,expected),"work_time_sign_matches":len(matches),
                   "unmatched":len(events)-len(matches),"increases":sum(r["delta"]>0 for r in events),
                   "decreases":sum(r["delta"]<0 for r in events)}
    separate=[{"decision_s":int(t),"candidate_publication_unchanged":
                    all(any(r["txn"]==old["txn"] and r["t"]==old["t"] for r in ledgers["Held"])
                        for old in packet["D_decisions"] if old["delta"]==1)}
              for t,packet in data["snapshots"].items() if int(t) in (45,145)]
    state={k:{key:value for key,value in r.items() if key not in ("presence","anchor")}
           for k,r in enumerate(proposal["trace"],1)}
    measurements={"cohort_end_s":180,"cohorts":result,"trace":state,
                  "simultaneity_review_windows":separate,
                  "confirmed_global_vehicle_links":0,"same_vehicle_truth_available":False}
    (public/"held-metrics.json").write_text(json.dumps(measurements,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for k,c,style in (("D","#9e583c","-"),("Held","#2b7670","--")):
        times=list(range(0,181,5))
        counts5=[18+sum(r["delta"] for r in ledgers[k] if r["t"]<=t) for t in times]
        ax[0].step(times,counts5,where="post",label=k,color=c,linestyle=style)
        ax[1].step(times,counts5,where="post",label=k,color=c,linestyle=style)
    ax[0].step(TIMES[:n],expected,where="post",label="Historical samples",color="#222",alpha=.65)
    ax[1].set(xlim=(140,170),ylim=(19,24),title="Temporary edge-duplicate hold",xlabel="Seconds")
    ax[0].set(title="Development clip · first 180 s",xlabel="Seconds",ylabel="Vehicles")
    for a in ax:
        a.grid(axis="y",alpha=.2)
        a.legend(frameon=False)
        a.spines[["top","right"]].set_visible(False)
    f.savefig(public/"comparison.png",dpi=155)
    plt.close(f)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","replay","trial","history","public"):
        parser.add_argument(k,type=Path)
    run(**vars(parser.parse_args()))
