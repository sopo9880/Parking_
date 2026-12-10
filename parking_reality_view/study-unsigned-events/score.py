"""Score anonymously after sealing. Detailed identifiers stay in local inference."""
import argparse
import json
from collections import Counter
from pathlib import Path
import sys

from engine import BASE
from source import Source, digest, read, save

sys.path.insert(0,str(BASE/"study-local-sequential"))
from evaluate import TIMES, aligned_truth, counts, restore, stats, tally, window_match


def metrics(rows, work, prediction, truth, end):
    n=TIMES.index(end)+1
    observed=[r for r in rows if r["parent"] is None and r["t"]<=end]
    reference=[r for r in work if r["t"]<=end]
    correspondences=window_match(reference,observed)
    return {"unique":stats(prediction[:n],truth["unique"][:n]),
            "occupied":stats(prediction[:n],truth["occupied"][:n]),
            "applied":tally(rows,end),"work_matches":len(correspondences),
            "work_total":len(reference),"unmatched_proposals":len(observed)-len(correspondences)}


def run(out,root,history,public):
    from matplotlib import use
    use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    local=out/"inference-local.json"
    if digest(local)!=read(out/"seal.json")["sha256"]:
        raise ValueError("The inference must be sealed before evaluating")
    data=read(local)
    st=data["state"]
    if len(st["packets"])!=247 or st["cursor"]!=1230:
        raise ValueError("Incomplete inference")
    work, withdrawn, _ = restore(root)
    truth=aligned_truth(history,TIMES)
    arms={"F":data["baseline"],**{k:st[k] for k in "GHI"}}
    series={k:counts(v) for k,v in arms.items()}
    series["Work"]=counts(work+withdrawn)
    series["Fixed 18"]=[18]*len(TIMES)
    by_window={label:{k:metrics(rows,work,series[k],truth,end) for k,rows in arms.items()}
               for label,end in (("first_180",180),("full",1230))}
    for label,end in (("first_180",180),("full",1230)):
        for k in ("Work","Fixed 18"):
            n=TIMES.index(end)+1
            by_window[label][k]={"unique":stats(series[k][:n],truth["unique"][:n]),
                                 "occupied":stats(series[k][:n],truth["occupied"][:n])}
    source=Source(root)
    by_prior_action={"+1":Counter(),"-1":Counter()}
    for row in arms["F"]:
        if row["parent"] is not None:
            continue
        path=source.candidates[row["candidate"]]["path_id"]
        updates=st["episodes"][path]["updates"]
        by_prior_action[f'{row["delta"]:+d}'][updates[-1]["behavior"] if updates else "NO_PATH"]+=1
    audit=data["baseline_audit"]
    audit["last_unsigned_behavior_by_F_primary_action"]={k:dict(v) for k,v in by_prior_action.items()}
    for key in ("opposite_shared_paths_discovered","opposite_shared_paths_applied"):
        audit[key]=len(audit[key])
    graph={(edge["from"],edge["to"]):edge for packet in st["packets"] for edge in packet["cross_hypotheses"]}
    behaviors=Counter(e["updates"][-1]["behavior"] for e in st["episodes"].values() if e["updates"])
    origins=Counter(e["updates"][-1]["origin"] for e in st["episodes"].values() if e["updates"])
    record={"baseline_audit":audit,"cohorts":by_window,"unsigned_paths":len(st["episodes"]),
            "behavior_at_last_update":dict(behaviors),"origin_at_last_update":dict(origins),
            "origin_changed":sum(len({row["origin"] for row in e["updates"]})>1 for e in st["episodes"].values()),
            "cross_camera":{"direction_class_time_pairs":len(graph),
                "also_appearance_compatible":sum(e["possible"] for e in graph.values()),
                "coincident_with_other_mover":sum(e["other_visible_movers"]>0 for e in graph.values()),
                "verified":0,"deferred_count_decisions":len({key for p in st["packets"] for key in p["blocked"]})},
            "after_910":{k:stats(v,truth["unique"],TIMES.index(910)) for k,v in series.items()},
            "corrections_I":dict(Counter(r["reason"] for r in st["I"] if r["parent"] is not None)),
            "actual_vehicle_identity_accuracy":None,"actual_facility_entry_exit_accuracy":None}
    public.mkdir(parents=True,exist_ok=True)
    (public/"metrics.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    save(out/"evaluation-local.json",{"times":TIMES,"prediction":series,"reference":truth})

    fig,axes=plt.subplots(1,3,figsize=(13,4.1),layout="constrained")
    time=np.array(TIMES)/60
    expected=np.array(truth["unique"])
    axes[0].step(time,expected,where="post",color="#111",label="Historical unique")
    for arm,label,color in (("F","F · baseline","#a65138"),("I","G / H / I","#136c6a"),
                            ("Work","Work archive","#71518c")):
        axes[0].step(time,series[arm],where="post",label=label,color=color,alpha=.85)
        axes[1].plot(time,np.cumsum(np.array(series[arm])-expected),label=label,color=color)
    arms_plot=["F","G","H","I","Work"]
    bars=axes[2].bar(arms_plot,[by_window["full"][k]["unique"]["exact_change"] for k in arms_plot],
                     color=["#a65138","#136c6a","#136c6a","#136c6a","#71518c"])
    axes[2].bar_label(bars,padding=4)
    axes[2].set_ylim(0,14)
    axes[0].set(title="Historical unique count comparison",xlabel="Minutes",ylabel="Vehicles")
    axes[1].set(title="Cumulative signed error",xlabel="Minutes",ylabel="Vehicle-samples")
    axes[2].set(title="Exact signed changes",ylabel="Matches out of 14")
    axes[0].legend(frameon=False,fontsize=8)
    for axis in axes:
        axis.spines[["top","right"]].set_visible(False)
        axis.grid(axis="y",alpha=.18)
    fig.savefig(public/"comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("out","root","history","public"):
        cli.add_argument(name,type=Path)
    run(**vars(cli.parse_args()))
