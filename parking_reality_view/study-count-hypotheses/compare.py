"""Compare the three sealed policies on identical historical sample times."""
import argparse
import json
from pathlib import Path
import sys

from hypothesize import BASE
sys.path.insert(0,str(BASE/"study-local-sequential"))
from evaluate import TIMES,aligned_truth,counts,stats,window_match,restore
from source import digest,read,save


def check_seal(folder,name):
    p=folder/name
    if digest(p)!=read(folder/"seal.json")["sha256"]:
        raise ValueError("Inputs must be sealed before evaluation")
    return p


def run(root,observations,same_view,hypotheses,history,public):
    p=check_seal(observations,"observations-local.json")
    q=check_seal(same_view,"comparison-local.json")
    r=check_seal(hypotheses,"hypotheses-local.json")
    data=read(p)
    held=read(q)
    trial=read(r)
    if trial["source"]!=digest(p) or held["input_seal"]!=digest(p):
        raise ValueError("Different D snapshot supplied to comparison")
    period=trial["case_period_s"]
    if [x["t"] for x in trial["packets"]]!=list(range(0,period+1,5)):
        raise ValueError("Incomplete replay")
    ledgers={"D":[r for k,s in data["snapshots"].items() if int(k)<=period for r in s["D_decisions"]],
             "same_view_hold":held["new_ledger"],"cross_view_hypotheses":trial["displayed_deltas"]}
    for j,packet in enumerate(trial["packets"]):
        current=18+sum(x["delta"] for x in ledgers["cross_view_hypotheses"] if x["t"]<=packet["t"])
        if not packet["lower"]==packet["displayed"]==current<=packet["upper"]:
            raise ValueError("Display lineage or interval mismatch on packet "+str(j))
        independent=18+sum(x["delta"] for x in ledgers["D"] if x["t"]<=packet["t"])
        if independent!=packet["upper"]:
            raise ValueError("Separate branch no longer reproduces the frozen D ledger")
    work,corrections,_=restore(root)
    work=[x for x in work if x["t"]<=period]
    n=TIMES.index(period)+1
    ref=aligned_truth(history,TIMES)["unique"][:n]
    series={k:counts(rows)[:n] for k,rows in ledgers.items()}
    series["Work"]=counts(work+corrections)[:n]
    series["Fixed 18"]=[18]*n
    results={}
    for k,estimate in series.items():
        decisions=ledgers.get(k,[])
        matches=window_match(work,decisions) if k in ledgers else None
        results[k]={"unique":stats(estimate,ref),"increases":sum(x["delta"]>0 for x in decisions),
                    "decreases":sum(x["delta"]<0 for x in decisions),
                    "work_time_sign_matches":len(matches) if matches is not None else None,
                    "unmatched":len(decisions)-len(matches) if matches is not None else None}
    times={r["t"]:r for r in trial["packets"]}
    supported=[p for p in trial["packets"] if p["upper"]>p["lower"]]
    check={k:v for k,v in data["snapshots"].items() if int(k) in (45,145)}
    preserved={k:sum(r["delta"]>0 and r["t"]==int(k) for r in trial["displayed_deltas"])==
                    sum(r["delta"]>0 for r in pkt["D_decisions"]) for k,pkt in check.items()}
    summary={"cohort_end_s":period,"results":results,"counts_every_5s":trial["packets"],
             "active_unresolved_at_end":trial["packets"][-1]["unresolved_active"],
             "uncertain_count_packet_total":len(supported),
             "uncertain_count_first_last_s":[supported[0]["t"],supported[-1]["t"]] if supported else [],
             "at_historical_times_inside_supported_interval":sum(
                   times[t]["lower"]<=actual<=times[t]["upper"] for t,actual in zip(TIMES[1:n],ref[1:],strict=True)),
             "late_separations":sum(h["resolved"] for h in trial["hypotheses"]),
             "positive_candidates_across_entire_cohort":sum(r["delta"]==1 for r in ledgers["D"]),
             "confirmed_cross_identity_links":len(trial["confirmed_identity_links"]),
             "review_window_separate_decisions_preserved":preserved,
             "proposal_decisions":[{"t":q["t"],"matching_evidence_candidates":len(q.get("assessed",[])),
                         "decision":q["decision"],"cues":[{k:v for k,v in a.items() if k!="anchor"}
                                                           for a in q.get("assessed",[])]}
                         for q in trial["checks"]],
             "hypotheses":[{k:v for k,v in h.items() if k not in ("anchor","other","initial_evidence")} |
                  {"evidence":{k:v for k,v in h["initial_evidence"].items() if k!="anchor"}}
                  for h in trial["hypotheses"]],
             "facility_true_count_interval_validated":None}
    public.mkdir(parents=True,exist_ok=True)
    (public/"metrics.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    save(hypotheses/"evaluation-local.json",{"times":TIMES[:n],"history":ref,"series":series})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f,(a,b)=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    t=[x["t"] for x in trial["packets"]]
    a.fill_between(t,[times[v]["lower"] for v in t],[times[v]["upper"] for v in t],
                   step="post",color="#b0cdca",label="Supported range")
    for k,label,color,style in (("D","D","#b06443","-"),("same_view_hold","Same-view hold","#695783",":"),
                               ("cross_view_hypotheses","Cross-view display","#126462","--")):
        seq=[18+sum(r["delta"] for r in ledgers[k] if r["t"]<=v) for v in t]
        a.step(t,seq,where="post",label=label,color=color,linestyle=style)
    a.step(TIMES[:n],ref,where="post",color="#242424",label="Historical samples",alpha=.7)
    b.step(t,[times[v]["unresolved_active"] for v in t],where="post",label="Open identity hypotheses",color="#73578a")
    b.step(t,[times[v]["upper"]-times[v]["lower"] for v in t],where="post",
           label="Count uncertainty width",color="#146f68",linestyle="--")
    for panel,ttl,y in ((a,"Vehicle count display and supported range","Vehicles"),(b,"Active uncertainty","Count")):
        panel.set(xlabel="Seconds",ylabel=y,title=ttl)
        panel.legend(frameon=False,fontsize=8)
        panel.spines[["top","right"]].set_visible(False)
        panel.grid(axis="y",alpha=.18)
    f.savefig(public/"comparison.png",dpi=155)
    plt.close(f)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("root","observations","same_view","hypotheses","history","public"):
        cli.add_argument(k,type=Path)
    run(**vars(cli.parse_args()))
