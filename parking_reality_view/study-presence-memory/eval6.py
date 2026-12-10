"""Score sealed first-180s results and publish only anonymous audit information."""
import argparse
from collections import Counter
import json
from pathlib import Path

from observe import BASE
from assess import graph_evidence, near, unique_direction_matches
from source import Source, digest, read, save
from evaluate import TIMES, aligned_truth, counts, restore, stats, window_match


def check_ledger(ledger):
    applied={}
    cancelled=set()
    for row in ledger:
        parent=row.get("parent")
        if parent is not None:
            old=applied[parent]
            if (parent in cancelled or old["t"]>=row["t"] or old["delta"]!=-row["delta"] or
                row["confirmed_graph_available"]>row["t"] or row["seen"]>row["t"]):
                raise ValueError("Invalid reversal clock or transaction")
            cancelled.add(parent)
        else:
            applied[row["txn"]]=row


def audit_table(run):
    baseline=run["baseline_diagnostics"]
    mappings=run["presence"]["D"]["trace"]
    suppress={(r["move"],r["delta"]):r["status"] for r in mappings if "status" in r}
    index={r["txn"]:r for r in run["rows"]["E"]}
    reversed_proposals={(index[r["parent"]]["proposal_path"],index[r["parent"]]["delta"]):r
                        for r in index.values() if r["parent"] is not None}
    table=[]
    for i,r in enumerate(baseline,1):
        correction=reversed_proposals.get((r["move"],r["delta"]))
        decision=suppress.get((r["episode"],r["delta"]))
        cause="UNRESOLVED"
        if decision=="SUPPRESSED_RESTART_OF_COUNTED_PRESENCE":
            cause="SUPPORTED_LOCAL_RESTART"
        elif decision=="SUPPRESSED_INITIAL_PRESENCE":
            cause="SUPPORTED_INITIAL_PRESENCE"
        elif correction:
            cause=correction["observation_kind"]
        elif r["delta"]==1 and r["accounting_balance_for_B_episode"]==0:
            cause="PAIRED_IN_ORIGINAL_LEDGER"
        elif r["delta"]==1 and r["outward_observed"]:
            cause="OUTWARD_EVIDENCE_WITHOUT_MATCHING_DEBIT"
        elif r["delta"]==1 and r["observed_after_publication"]:
            cause="OBSERVATION_CONTINUES_OR_PARKS"
        elif r["delta"]==-1:
            cause="DIRECTIONAL_LOSS_IDENTITY_UNVERIFIED"
        table.append({"case":i,"action":"increase" if r["delta"]>0 else "decrease",
                      **{k:r[k] for k in ("accounting_balance_for_B_episode","initial_chain",
                         "prior_stationary_s","other_local_motion_count","other_camera_hypothesis",
                         "later_linked_detection","observed_after_publication","outward_observed",
                         "confirmed_local_paths")},
                      "audit_reason":cause,"D_decision":decision,
                      "E_reversal":correction["timing"] if correction else None})
    return table


def run(root,local,history,public):
    path=local/"inference-local.json"
    if digest(path)!=read(local/"seal.json")["sha256"]:
        raise ValueError("Score only sealed observations")
    replay=read(path)
    for k in "DE":
        check_ledger(replay["rows"][k])
    work,cancels,_=restore(root)
    wanted=[r for r in work if r["t"]<=180]
    n=TIMES.index(180)+1
    truth=aligned_truth(history,TIMES)
    predictions={k:counts(rows)[:n] for k,rows in replay["rows"].items()}
    predictions["Work"]=counts(work+cancels)[:n]
    predictions["Fixed 18"]=[18]*n
    src=Source(root)
    graphs=graph_evidence(src,180,root)
    on_time_complete={k:sum(bool(near(graphs if k=="A" else [r for r in graphs if r["fps"]==5],r,r["t"]))
                            for r in wanted) for k in "AC"}
    direction=unique_direction_matches(replay["direction_schedule"],wanted)
    on_time={**on_time_complete,**{k:direction for k in "BDE"}}
    arms={}
    matches_by_arm={}
    for k,p in predictions.items():
        ledger=replay["rows"].get(k,[])
        decided=[r for r in ledger if r.get("parent") is None]
        matches=window_match(wanted,decided) if k in replay["rows"] else None
        matches_by_arm[k]=list(matches) if matches is not None else []
        arms[k]={"unique":stats(p,truth["unique"][:n]),"occupied":stats(p,truth["occupied"][:n]),
                 "work_matches":len(matches) if matches is not None else None,
                 "unmatched_decisions":len(decided)-len(matches) if matches is not None else None,
                 "increases":sum(r["delta"]==1 for r in decided),"decreases":sum(r["delta"]==-1 for r in decided),
                 "reversals":sum(r.get("parent") is not None for r in ledger),
                 "net_ledger":sum(r["delta"] for r in ledger) if k in replay["rows"] else None,
                 "direction_by_work_judgement":on_time.get(k),"last_count":p[-1]}
    audits=audit_table(replay)
    base=replay["baseline_diagnostics"]
    reversals=[{k:r[k] for k in ("t","seen","reason","delta","confirmed_graph_available","timing","observation_kind")}
               for r in replay["rows"]["E"] if r["parent"] is not None]
    presence={k:{"origin_at_observation":dict(Counter(r["origin"] for r in d["trace"] if "origin" in r)),
                 "decision_disposition":dict(Counter(r["status"] for r in d["trace"] if "status" in r)),
                 "existence_records":len(d["entities"])} for k,d in replay["presence"].items()}
    acceptance={k:{"direction_retained":on_time[k]>=on_time["B"],
                   "exact_change_retained":arms[k]["unique"]["exact_change"]>=4,
                   "fewer_unmatched":arms[k]["unmatched_decisions"]<arms["B"]["unmatched_decisions"],
                   "improved_mae":arms[k]["unique"]["mae"]<arms["B"]["unique"]["mae"]} for k in "DE"}
    result={"window":"first 180 seconds","metrics":arms,"case_audit_17":audits,
            "open_B_positive_episodes":sum(r["delta"]==1 and r["accounting_balance_for_B_episode"]==1 for r in base),
            "B_debits_without_original_credit":sum(r["delta"]==-1 and r["accounting_balance_for_B_episode"]==-1 for r in base),
            "B_open_positives_with_outgoing_evidence":sum(r["delta"]==1 and
                r["accounting_balance_for_B_episode"]==1 and r["outward_observed"] for r in base),
            "presence":presence,"reversals_E":reversals,"adoption_checks":acceptance,
            "independent_vehicle_identity_accuracy":None,"rating_after_seal":True}
    public.mkdir(parents=True,exist_ok=True)
    (public/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    save(local/"counts-evaluation-local.json",{"times":TIMES[:n],"history":truth["unique"][:n],
                                             "prediction":predictions,"matches":matches_by_arm})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for k,c in zip("ABCDE",["#835441","#d29e36","#64778a","#247273","#6560a1"],strict=True):
        ax[0].step(TIMES[:n],predictions[k],where="post",label=k,color=c)
    ax[0].step(TIMES[:n],truth["unique"][:n],where="post",label="Historical unique",color="#18191b",lw=2)
    ax[0].legend(frameon=False,ncol=2)
    ax[0].set(title="Observed count history",xlabel="Seconds",ylabel="Vehicles")
    bars=ax[1].bar(list("ABCDE"),[arms[k]["unique"]["mae"] for k in "ABCDE"],
                   color=["#835441","#d29e36","#64778a","#247273","#6560a1"])
    ax[1].bar_label(bars,fmt="%.3f",padding=3)
    ax[1].set(title="Historical unique count error",ylabel="MAE (vehicles)",ylim=(0,4))
    for a in ax:
        a.grid(axis="y",alpha=.2)
        a.spines[["top","right"]].set_visible(False)
    f.savefig(public/"comparison.png",dpi=150)
    plt.close(f)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","local","history","public"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
