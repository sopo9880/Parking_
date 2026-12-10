"""Evaluate only sealed runs, and audit the observation gap to Work."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median
import sys

from pilot import BASE, HERE
from source import Source, digest, read, save
from adjudicate import directional, motion_score

sys.path.insert(0,str(BASE/"study-local-sequential"))
from evaluate import TIMES, aligned_truth, counts, restore, stats, tally, window_match


def describe_delay(rows, delta):
    rows=[r for r in rows if r["delta"]==delta and r["first_pixel"] is not None]
    def summary(values):
        return {"median":median(values),"min":min(values),"max":max(values)} if values else None
    return {"first_pixel_to_publish_s":summary([round(r["t"]-r["first_pixel"],3) for r in rows]),
            "path_available_to_publish_s":summary([round(r["t"]-r["path_available"],3) for r in rows]),
            "last_evidence_to_publish_s":summary([round(r["t"]-r["seen"],3) for r in rows])}


def observation_audit(src, reference, end):
    cases=[]
    for work in reference:
        t=work["t"]
        direction=work["delta"]
        options={}
        for fps,paths in src.graphs.items():
            for r in paths:
                if r["first_s"]>t+5 or r["last_s"]<t-5 or r["first_s"]>end:
                    continue
                path=[point for point in r["path"] if point[0]<=min(end,t+5)]
                if not path or not directional(path,direction) or motion_score(path)[1]<2:
                    continue
                endpoint=(path[0][0] if direction>0 else path[-1][0])
                if abs(t-endpoint)>5:
                    continue
                options.setdefault(str(fps),[]).append({"last_pixel":path[-1][0],
                    "ready":r["available_s"],"camera":r["camera"]})
        hits=[row for group in options.values() for row in group]
        cases.append({"work_t":t,"delta":direction,"paths":len(hits),
                      "path_released_by_work_decision":sum(r["ready"]<=t and r["last_pixel"]<=t for r in hits),
                      "path_pixels_visible_but_link_delayed":sum(r["ready"]>t and r["last_pixel"]<=t for r in hits),
                      "path_needs_later_pixels":sum(r["last_pixel"]>t for r in hits),
                      "same_vehicle_verified":None})
    return cases


def run(out,root,history,results):
    path=out/"inference-local.json"
    if digest(path)!=read(out/"seal.json")["sha256"]:
        raise ValueError("Run must be sealed")
    trial=read(path)
    end=trial["end"]
    n=TIMES.index(end)+1
    work, changes, _=restore(root)
    reference=[r for r in work if r["t"]<=end]
    truth=aligned_truth(history,TIMES)
    tested={k:counts(rows)[:n] for k,rows in trial["rows"].items()}
    tested["Work"]=counts(work+changes)[:n]
    tested["Fixed 18"]=[18]*n
    grades={}
    matched={}
    for arm in ("J","K"):
        published={}
        for row in trial["rows"][arm]:
            if not row["first_pixel"]<=row["last_pixel"]<=row["t"] or row["path_available"]>row["t"]:
                raise ValueError("Publication has later evidence")
            key=(row["episode"],row["delta"])
            if key in published:
                raise ValueError("The same episode was published twice with the same sign")
            if row["reason"]=="COUNTED_EPISODE_DIRECTIONAL_LOSS" and (row["episode"],1) not in published:
                raise ValueError("The decrease has no earlier or same-packet increase")
            published[key]=row["t"]
    for k,series in tested.items():
        rows=trial["rows"].get(k,[])
        decisions=[r for r in rows if r["parent"] is None]
        if k in trial["rows"]:
            hit=window_match(reference,decisions)
            matched[k]=[i for i in hit]
        counts_by_episode=Counter(r.get("episode",r["candidate"]) for r in decisions if r["delta"]==1)
        grades[k]={"unique":stats(series,truth["unique"][:n]),"occupied":stats(series,truth["occupied"][:n]),
                   "totals":tally(rows,end),"work_matches":len(matched[k]) if k in matched else None,
                   "unmatched_local":len(decisions)-len(matched[k]) if k in matched else None,
                   "additional_increases_same_episode":sum(max(0,v-1) for v in counts_by_episode.values()),
                   "paired_increase_decrease_episodes":len(set(counts_by_episode)&
                       {r.get("episode",r["candidate"]) for r in decisions if r["delta"]==-1}),
                   "increase_delay":describe_delay(decisions,1),"decrease_delay":describe_delay(decisions,-1)}
    failures={}
    for k in ("J","K"):
        f=grades["F"]["unique"]
        row=grades[k]["unique"]
        failures[k]={"mae_no_worse_than_F_and_G":row["mae"]<=min(f["mae"],grades["G"]["unique"]["mae"]),
                     "at_least_F_exact_change":row["exact_change"]>=f["exact_change"],
                     "at_least_F_work_match":grades[k]["work_matches"]>=grades["F"]["work_matches"],
                     "strict_behavior_improvement":row["exact_change"]>f["exact_change"] or
                         grades[k]["work_matches"]>grades["F"]["work_matches"],
                     "false_changes_no_worse_than_F":row["false_changes_in_unchanged_intervals"]<=
                         f["false_changes_in_unchanged_intervals"]}
    reasons={}
    for k in ("J","K"):
        last={(r["path"],r["phase"]):r["reason"] for r in trial["trace"] if r["arm"]==k}
        reasons[k]=dict(Counter(last.values()))
    source=Source(root)
    audit=observation_audit(source, reference,end)
    for i,case in enumerate(audit):
        case["matched_arms"]=[k for k,indices in matched.items() if i in indices]
    save(out/"work-diagnostic-local.json",audit)
    k_rows=trial["rows"]["K"]
    closed={r["episode"] for r in k_rows if r["delta"]==-1}
    exits={r["path"]:r["reason"] for r in trial["trace"] if r["arm"]=="K" and r["phase"]=="exit"}
    open_reasons=Counter(exits.get(r["candidate"],"NO_LATER_EXIT_ASSESSMENT") for r in k_rows
                         if r["delta"]==1 and r["episode"] not in closed)
    suffix=({k:stats(v,truth["unique"][:n],TIMES.index(190)) for k,v in tested.items()} if end>180 else {})
    result={"end":end,"after_pilot":suffix,"K_uncancelled_increases_last_local_exit_check":dict(open_reasons),"work_proposals":dict(Counter(str(r["delta"]) for r in reference)),
            "metrics":grades,"latest_reasons_by_path_phase":reasons,"pass_checks":failures,
            "extension_qualified":any(all(r.values()) for r in failures.values()),
            "work_observation_audit":{k:sum(bool(r[k]) for r in audit)
                 for k in ("paths","path_released_by_work_decision","path_pixels_visible_but_link_delayed",
                           "path_needs_later_pixels")},
            "work_observation_audit_cases":[{k:v for k,v in row.items() if k!="work_t"} for row in audit],
            "identities_verified":None}
    import json
    results.mkdir(parents=True,exist_ok=True)
    (results/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    plot(results, tested, truth["unique"][:n],n)


def plot(results, tested, truth,n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    times=TIMES[:n]
    fig,ax=plt.subplots(figsize=(8.5,4.5),layout="constrained")
    ax.step(times,truth,where="post",color="#18191a",linewidth=2.5,label="Historical unique")
    for k,c in (("F","#a44b35"),("G","#687384"),("J","#cf962a"),("K","#11746d"),("Work","#725689")):
        ax.step(times,tested[k],where="post",label=k,color=c)
    ax.set(xlabel="Seconds",ylabel="Vehicles",title=f"First {times[-1]} seconds · count comparisons")
    ax.legend(ncol=3,frameon=False)
    ax.grid(axis="y",alpha=.2)
    fig.savefig(results/"comparison.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("out","root","history","results"):
        cli.add_argument(name,type=Path)
    run(**vars(cli.parse_args()))
