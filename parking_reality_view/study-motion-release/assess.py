"""Post-seal measurement of perception availability and frozen count decisions."""
from collections import Counter
from pathlib import Path
from statistics import median
import argparse
import json
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

from run import BASE
from source import CAMS, Source, close_at, digest, read, save
from adjudicate import directional, motion_score

sys.path.insert(0,str(BASE/"study-local-sequential"))
from evaluate import TIMES, restore, aligned_truth, counts, stats, window_match


def link_clocks(src,root,end):
    clocks={}
    for fps in (2,5):
        for cam in CAMS:
            by_node=[]
            by_point={}
            for t in src.rows:
                if t>end:
                    break
                if round(t*10)%(10//fps):
                    continue
                for box in src.observations(cam,t):
                    by_point[t,tuple(box)]=len(by_node)
                    by_node.append(t)
            archive=root/"temporal-field"/f"{fps}fps"/f"{cam}-temporal-checkpoint.json"
            commits={(a,b):when for a,b,when in read(archive)["links"] if when<=end}
            clocks[fps,cam]=(by_point,commits)
    return clocks


def graph_evidence(src,end,root):
    baseline=[]
    clocks=link_clocks(src,root,end)
    for fps,paths in src.graphs.items():
        for track in paths:
            all_points=[r for r in track["path"] if r[0]<=end]
            if not all_points:
                continue
            cam=track["camera"]
            index,commits=clocks[fps,cam]
            nodes=[index.get((t,tuple(box))) for t,box in all_points]
            for delta in (1,-1):
                direction=None
                first_motion=None
                for i in range(2,len(all_points)+1):
                    prefix=all_points[:i]
                    if motion_score(prefix)[1]>=2:
                        if first_motion is None:
                            first_motion=prefix[-1][0]
                        if directional(prefix,delta):
                            direction=(i,prefix)
                            if delta>0:
                                break
                if direction is None:
                    continue
                i,prefix=direction
                endpoint=prefix[0 if delta>0 else -1][0]
                used=[commits.get((a,b)) for a,b in zip(nodes[:i],nodes[1:i])]
                baseline.append({"delta":delta,"pixel":endpoint,"camera":cam,"fps":fps,
                    "first_detection":all_points[0][0],"motion_pixel":first_motion,
                    "direction_pixel":prefix[-1][0],"individual_link_clock":max(used) if all(x is not None for x in used) else None,
                    "segment_final":track["decision_s"],"available":track["available_s"],
                    "delivered":close_at(track["available_s"])})
    return baseline


def near(rows, work, available=None):
    out=[r for r in rows if r["delta"]==work["delta"] and abs(r["pixel"]-work["t"])<=5
         and (available is None or r["delivered"]<=available)]
    return sorted(out,key=lambda r:(r["delivered"],abs(r["pixel"]-work["t"])))


def unique_direction_matches(deliveries, work):
    cells=[near(deliveries,r,r["t"]) for r in work]
    identities=sorted({(r["delta"],r["event"]) for cell in cells for r in cell})
    columns={k:i for i,k in enumerate(identities)}
    cost=np.full((len(work),len(identities)+len(work)),30.)
    cost[:,:len(identities)]=100.
    for ix,(reference,cell) in enumerate(zip(work,cells,strict=True)):
        for row in cell:
            index=columns[row["delta"],row["event"]]
            cost[ix,index]=min(cost[ix,index],abs(row["pixel"]-reference["t"]))
    rows,assigned=linear_sum_assignment(cost)
    return int(sum(cost[a,b]<30. for a,b in zip(rows,assigned)))


def timing(rows,key1,key2):
    values=[r[key2]-r[key1] for r in rows
            if r[key1] is not None and r[key2] is not None and r[key2]>=r[key1]]
    return {"median_s":round(median(values),3),"n":len(values)} if values else {"median_s":None,"n":0}


def score(out,root,history,results):
    local=out/"inference-local.json"
    seal=read(out/"seal.json")
    if digest(local)!=seal["sha256"]:
        raise ValueError("Evaluation must follow inference sealing")
    artifact=read(local)
    end=artifact["end"]
    src=Source(root)
    old=graph_evidence(src,end,root)
    work,corrections,_=restore(root)
    wanted=[r for r in work if r["t"]<=end]
    new={fps:[item for block in artifact["streams"] if block["fps"]==fps
              for item in block["direction_schedule"]] for fps in (2,5)}
    cases=[]
    for r in wanted:
        a=near(old,r)
        a_ontime=near(old,r,r["t"])
        b=near(new[5],r)
        b_ontime=near(new[5],r,r["t"])
        secondary=near(new[2],r,r["t"])
        cases.append({"work_t":r["t"],"delta":r["delta"],"old_match":bool(a),
                      "old_ontime":bool(a_ontime),"old_pixels_available":any(x["direction_pixel"]<=r["t"] for x in a),
                      "B_C_5fps_ontime":bool(b_ontime),"2fps_ontime":bool(secondary),
                      "A_delivery":a[0]["delivered"] if a else None,
                      "BC_delivery":close_at(b[0]["delivered"]) if b else None})
    save(out/"work-cases-local.json",cases)
    old_with_clock=[x for x in old if x["delivered"]<=end]
    delay={"first_detector_to_direction_pixel":timing(old_with_clock,"first_detection","direction_pixel"),
           "first_motion_to_direction_pixel":timing(old_with_clock,"motion_pixel","direction_pixel"),
           "direction_pixel_to_link_commit":timing(old_with_clock,"direction_pixel","individual_link_clock"),
           "commit_to_segment_final":timing(old_with_clock,"individual_link_clock","segment_final"),
           "segment_final_to_graph_available":timing(old_with_clock,"segment_final","available"),
           "graph_available_to_engine_tick":timing(old_with_clock,"available","delivered")}
    history=aligned_truth(history,TIMES)
    n=TIMES.index(end)+1
    predictions={k:counts(rows)[:n] for k,rows in artifact["rows"].items()}
    predictions["Work"]=counts(work+corrections)[:n]
    scores={}
    for k,v in predictions.items():
        ledger=artifact["rows"].get(k,[])
        episodes=Counter((r["episode"],r["delta"]) for r in ledger)
        if any(x>1 for x in episodes.values()):
            raise ValueError(f"Duplicate signed episode in {k}")
        if any(r["path_available"]>r["t"] or r["last_pixel"]>r["t"] for r in ledger):
            raise ValueError(f"Future path entered {k}")
        matched=window_match(wanted,ledger) if k in artifact["rows"] else None
        scores[k]={"unique":stats(v,history["unique"][:n]),"decision_count":len(ledger),
                   "work_count_matches":len(matched) if matched is not None else None,
                   "unmatched_count_decisions":len(ledger)-len(matched) if matched is not None else None,
                   "increase":sum(r["delta"]==1 for r in ledger),"decrease":sum(r["delta"]==-1 for r in ledger),
                   "count_delay":timing(ledger,"first_pixel","t"),
                   "direction_path_available_to_count":timing(ledger,"path_available","t"),
                   "duplicate_signed_episodes":sum(v-1 for v in episodes.values())}
    dirs={label:sum(x[label] for x in cases)
          for label in ("old_match","old_ontime","old_pixels_available","B_C_5fps_ontime","2fps_ontime")}
    paired=[r["A_delivery"]-r["BC_delivery"] for r in cases
            if r["A_delivery"] is not None and r["BC_delivery"] is not None]
    load={str(f):sum(len(s["events"]) for s in artifact["streams"] if s["fps"]==f) for f in (2,5)}
    load["A"]=len(artifact["baseline_episodes"])
    validations=dict(Counter(r["status"] for r in artifact["validation"]))
    conditional={k:bool(dirs["B_C_5fps_ontime"]>dirs["old_ontime"] and paired and median(paired)>0
                    and load["5"]<=load["A"] and
                    scores[k]["unmatched_count_decisions"]<=scores["A"]["unmatched_count_decisions"])
                 for k in "BC"}
    result={"end":end,"work_events":len(wanted),"scores":scores,"direction_windows":dirs,
            "work_direction_cases":[{"case":i, "direction":r["delta"],
                "A_on_time":r["old_ontime"],"BC_5fps_on_time":r["B_C_5fps_ontime"],
                "parallel_2fps_on_time":r["2fps_ontime"],
                "same_direction_packet_lead_s":r["A_delivery"]-r["BC_delivery"]
                    if r["A_delivery"] is not None and r["BC_delivery"] is not None else None}
                for i,r in enumerate(cases,1)],
            "unique_direction_links_on_time":{str(f):unique_direction_matches(new[f],wanted) for f in (2,5)},
            "baseline_stage_delays":delay,"comparable_work_direction_delivery_gain_s":
            {"samples":len(paired),"median":median(paired) if paired else None},
            "provisional_episodes":load,"validation":validations,
            "validated_unique_episodes":artifact["validated_episodes"],
            "provisional_last_observation_with_competition":{str(f):sum(
                 row["competing_sources"]>1 or row["competing_destinations"]>1
                 for stream in artifact["streams"] if stream["fps"]==f for row in stream["events"].values()) for f in (2,5)},
            "continuation_criteria_pass":conditional,
            "pipeline_runtime_s":seal["runtime_s"],"edge_build_s":seal["cache_edge_build_s"],
            "flow":{str(f):{key:sum(s["edge_metrics"][key] for s in artifact["streams"] if s["fps"]==f)
                 for key in ("flow_attempts","flow_supported","ambiguous_moving_edges")} for f in (2,5)},
            "independent_identity_accuracy":None}
    results.mkdir(parents=True,exist_ok=True)
    (results/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for k,v in predictions.items():
        ax[0].step(TIMES[:n],v,where="post",label=k)
    ax[0].step(TIMES[:n],history["unique"][:n],where="post",color="#17191b",lw=2,label="Historical count")
    ax[0].legend(frameon=False,fontsize=8)
    ax[0].set(xlabel="Seconds",ylabel="Vehicles",title="Frozen K using each path feed")
    bars=ax[1].bar(["A","B / C · 5 FPS","Parallel · 2 FPS"],
                   [dirs[k] for k in ("old_ontime","B_C_5fps_ontime","2fps_ontime")],color=["#a65a3b","#247975","#73849c"])
    ax[1].bar_label(bars,padding=3)
    ax[1].set(ylim=(0,len(wanted)+1),title="On-time same-direction Work windows",ylabel=f"Out of {len(wanted)}")
    for a in ax:
        a.grid(axis="y",alpha=.2)
        a.spines[["top","right"]].set_visible(False)
    fig.savefig(results/"comparison.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("out","root","history","results"):
        p.add_argument(name,type=Path)
    score(**vars(p.parse_args()))
