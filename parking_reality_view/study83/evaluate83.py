"""Replay unchanged lifecycle policies and evaluate only after map fitting is sealed."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from audit81 import bind
from frames82 import VIEWS,INDICES,panel_quads,save
from observe83 import RULE,load,stream,put
from score82 import count_stats
from space83 import W,H,dist


def masks(folder):
    with np.load(folder/"masks.npz") as static:
        return {k:static[k].copy() for k in static.files}


def occupy(graph,output):
    slots=graph["slots"]
    labels=[{"slot":s["id"],"state":"UNKNOWN","vehicle":None} for s in slots]
    used=set()
    for group,status in (("observed","OBSERVED_OCCUPIED"),("estimated","ESTIMATED_OCCUPIED")):
        parked=[v for v in output[group] if v["motion"]=="PARKED"]
        if not slots or not parked:
            continue
        candidate=[s for s in slots if s["id"] not in used]
        if not candidate:
            break
        points=np.asarray([v["contact"] for v in parked])
        ratio=np.asarray([[dist(p,s["center"])/max(12,s["box_width"]) for s in candidate] for p in points])
        rr,cc=linear_sum_assignment(np.where(ratio<.40,ratio,100))
        for i,j in zip(rr,cc):
            if ratio[i,j]>=.40:
                continue
            sid=candidate[j]["id"]
            used.add(sid)
            labels[sid]={"slot":sid,"state":status,"vehicle":parked[i]["id"]}
    return labels


def replay(a,tile,Lifecycle):
    folder=a.maps/tile/"initial"
    graph=load(folder/"graph.json")
    # Marking-only regions are useful for inspection but do not affect identity or persistence.
    graph_engine={**graph,"slots":[s for s in graph["slots"] if s["distinct_tracks"]>0]}
    static=masks(folder)["static"]
    C0=Lifecycle("F_RAW")
    D=Lifecycle("F_RAW")
    init_end=RULE["timeline"]["initial_only"][1]
    inverse_tick={}
    old_color={}
    other={}
    slot_stats=Counter()
    starts=perf_counter()
    latency=[]
    unknown=Counter()
    r81_frames=load(a.r81/"lifecycle"/tile/"counts.json")
    with (a.out/f"{tile}.jsonl").open("w",encoding="utf-8") as out:
        for row in stream(a.observations/f"{tile}.jsonl"):
            t=row["frame"]
            if t==init_end:
                integral=cv.integral(static.astype(np.uint8))
                C0.structure=integral
                D.structure=integral
                D.graph=graph_engine
            instant=perf_counter()
            control=C0.step(t,row["input"],row["glare"])
            current=D.step(t,row["input"],row["glare"])
            latency.append((perf_counter()-instant)*500)
            raw={x["id"]:x for x in row["input"]}
            outcome={}
            for key,res,cache in (("C",row["C"],other),("D",current,old_color)):
                for v in res["observed"]:
                    source=raw.get(v["source"],{})
                    cache[v["id"]]=source.get("rgb")
                outcome[key]={kind:[{**v,"rgb":cache.get(v["id"]),"outline_kind":"BOX_PROXY"} for v in res[kind]]
                              for kind in ("observed","estimated","unknown","exit_candidates")}
            occupancy=occupy(graph,current) if t>=init_end else []
            slot_stats.update(x["state"] for x in occupancy)
            put(out,{"frame":t,"direct":len(row["direct"]),**outcome,"occupancy":occupancy})
            for key,res in (("C",row["C"]),("C0",control),("D",current)):
                unknown[key]+=len(res["unknown"])
                unknown[key+"_denom"]+=sum(map(len,res.values()))
            inverse_tick[t]={"A_observed":r81_frames["F"][t][0],"A_total":sum(r81_frames["F"][t][:2]),
                "R80_total":sum(r81_frames["B80"][t][:2]),"B_direct":len(row["direct"]),
                "C_confirmed":len(row["C"]["observed"]),"C_total":len(row["C"]["observed"])+len(row["C"]["estimated"]),
                "C0_confirmed":len(control["observed"]),"C0_total":len(control["observed"])+len(control["estimated"]),
                "D_confirmed":len(current["observed"]),"D_total":len(current["observed"])+len(current["estimated"])}
    for key,engine in (("C0",C0),("D",D)):
        with (a.out/f"{tile}-{key}-transitions.jsonl").open("w",encoding="utf-8") as file:
            for event in engine.events:
                put(file,event)
    return inverse_tick,{"stage_seconds":perf_counter()-starts,
        "two_engines_amortized_cpu_latency_ms_p50_p95_p99":np.quantile(latency,[.5,.95,.99]).tolist(),
        "UNKNOWN_object_row_fraction":{m:unknown[m]/max(1,unknown[m+"_denom"]) for m in ("C","C0","D")},
        "slot_state_rows":slot_stats,"map_activation_tick":init_end,"state_before_activation":"empty topology in both C0 and D"}


def dropped(a,tile,stress):
    folder=a.maps/tile/"initial"
    static=masks(folder)["static"]
    g=load(folder/"graph.json")
    g["slots"]=[s for s in g["slots"] if s["distinct_tracks"]]
    observations=list(stream(a.observations/f"{tile}.jsonl"))
    proxy=[{"rows":r["input"],"glare":r["glare"]} for r in observations]
    result=[]
    for motion,duration,t,target in stress.scenes(proxy):
        n=round(duration*2)
        reference=[r["rows"] for r in proxy[t-12:t+n+8]]
        gt=[{r["id"] for r in rows} for rows in reference]
        missing=set(range(12,12+n))
        censored=[[r for r in rows if not (i in missing and r["id"]==target)] for i,rows in enumerate(reference)]
        identities=[{r["id"]:r["id"] for r in rows} for rows in censored]
        gold=[r["glare"] for r in proxy[t-12:t+n+8]]
        tally={}
        for key,graph in (("C0",{}),("D",g)):
            result_path,events,_=stress.process("F_RAW",censored,graph,static,gold)
            tally[key]=stress.score(result_path,events,gt,identities,target,missing)
        result.append({"motion":motion,"gap_seconds":duration,"frame":t,"source_track":target,"methods":tally})
    return result


def synthetic(stress):
    out={}
    for type_,length in (("edge_exit",2),("edge_exit_then_replacement",2),("parked_departure_unobserved",2),
                         ("park_cover",8),("rekey_parked",8),("crossing",8)):
        rows,truth,ids,graph,static,target,gaps,depart=stress.make_scenario(type_,round(length*2))
        d={}
        for name,g in (("C0",{}),("D",graph)):
            sequence,events,_=stress.process("F_RAW",rows,g,static)
            d[name]=stress.score(sequence,events,truth,ids,target,gaps,depart)
        out[type_]=d
    return out


def map_reference(a,tile):
    """Only evaluated after all graph output has been written."""
    reg=load(a.r82/"legacy-native-final-layout-exact.json")
    label=tile
    c_index=VIEWS.index(tile)
    cam=f"cctv{c_index+1}"
    roi=reg["rois"][cam]
    ow,oh=roi["output_size"]
    new=panel_quads(np.float32(load(a.monitor)["monitor_grid"]["grid_xy"])*2)[INDICES[c_index]]
    local_to_movie=cv.getPerspectiveTransform(np.float32([[0,0],[ow-1,0],[ow-1,oh-1],[0,oh-1]]),np.float32(roi["points"]))
    movie_to_local=cv.getPerspectiveTransform(new.astype(np.float32),np.float32([[-9.6,-13.5],[489.6,-13.5],[489.6,275.4],[-9.6,275.4]]))
    Hmat=movie_to_local@local_to_movie
    roles=[(k,v) for k,v in reg["slots"].items() if k.startswith(f"C{c_index+1}_")]
    pts=cv.perspectiveTransform(np.float32([[v["point"] for _,v in roles]]),Hmat)[0]
    inside=[(key,p.tolist()) for (key,_),p in zip(roles,pts,strict=True) if 0<=p[0]<W and 0<=p[1]<H]
    baseline=load(a.r80/"topology"/tile/"graph.json")["slots"]
    ours=load(a.maps/tile/"offline"/"graph.json")["slots"]
    table={}
    assignments={}
    for name,model in (("R80",baseline),("R83",ours)):
        matrix=np.asarray([[dist(s["center"],p) for _,p in inside] for s in model])
        outcomes={}
        for lim in (12,20,30):
            if matrix.size:
                rr,cc=linear_sum_assignment(np.where(matrix<=lim,matrix,100000))
                result=[{"slot_candidate":model[i]["id"],"operator_local":inside[j][0],
                         "distance_px":float(matrix[i,j])} for i,j in zip(rr,cc) if matrix[i,j]<=lim]
            else:
                result=[]
            outcomes[str(lim)]={"pairs":len(result),"unpaired_operator_positions":len(inside)-len(result),
                 "unpaired_candidates":len(model)-len(result),"median_px":float(np.median([x["distance_px"] for x in result])) if result else None}
            if lim==20:
                assignments[name]=result
        table[name]=outcomes
    return {"camera":label,"operator_positions_in_panel":len(inside),"operator_positions_outside":len(roles)-len(inside),
            "distance_threshold_sensitivity":table,"matched_at_20px":assignments,"operator_points_evaluation_only":inside,
            "scope":"Operational local points. Completeness and polygon/vehicle correspondence unverified."}


def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    bind(a.out,.55)
    from lifecycle import Lifecycle
    import stress
    historical=load(a.r81/"historical/historical-points.json")
    result={}
    for tile in VIEWS:
        counts,performance=replay(a,tile,Lifecycle)
        h=historical[tile]["historical"]
        times=[r["tick"] for r in h]
        true=[r["truth"] for r in h]
        methods={k:count_stats([counts[t][k] for t in times],true) for k in counts[times[0]]}
        ops=map_reference(a,tile)
        masked=dropped(a,tile,stress)
        total={m:{"mean_recovery":float(np.mean([r["methods"][m]["recovery_fraction"] for r in masked])) if masked else None,
                  "missing_proxy_rows":sum(r["methods"][m]["missing"] for r in masked),
                  "extra_proxy_rows":sum(r["methods"][m]["extra"] for r in masked),
                  "ID_switch_proxy":sum(r["methods"][m]["id_switches"] for r in masked),
                  "wrong_ID_proxy":sum(r["methods"][m]["wrong_merges"] for r in masked)} for m in ("C0","D")}
        result[tile]={"count_metrics":methods,"A_to_B_same_56_reference":True,"performance":performance,
                      "operator_posthoc":ops,"detection_dropouts":len(masked),"dropout_summary":total,
                      "direct_source_accepted_unchanged":True}
        save(a.out/f"{tile}-historical.json",{"counts":[{"frame":t,"truth":g,**counts[t]} for t,g in zip(times,true)],
          "operator_posthoc":ops})
        save(a.out/f"{tile}-dropout.json",masked)
        print(f"{tile}: {len(masked)} dropout cases, D MAE {methods['D_total']['mae']:.3f}",flush=True)
    save(a.out/"metrics.json",{"views":result,"known_truth_synthetic":synthetic(stress),"field_object_truth":None,
         "site_generalization":None,"field_true_exit_and_vehicle_ID":None,
         "D_definition":"D and C0 share masked initial geometry and detector packets; D adds frozen initial topology at tick 600."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("maps","observations","r80","r81","r82","monitor","out"):
        p.add_argument(name,type=Path)
    main(p.parse_args())
