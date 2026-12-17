"""Recount the numerical claims independently of the primary evaluator.

The same renderer recovers the sensor-row permutation. Reference construction uses
the frame graph, not the agent chains. Intersection counts use integer incidence,
not set IoU. Matching uses augmenting paths, not linear assignment.
"""
import sys, os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from collections import defaultdict, Counter
from itertools import groupby
import gc, math, random
import numpy as np
from corpus import TEST, DEV, ARMS, TYPES, read, store, load_scene, name, fingerprint
from blind import guard, arm_data, locator, REPORT, write
from units import ARMS as SCALE, where, COLS, transform


def require(test,msg):
    if not test:
        raise ValueError(str(msg))


def by_frame(number):
    """New reference path: use angles in degrees and the frame's membership list."""
    def data(field):
        return read(store()/"annotations"/name(number,field))
    agents=data("agents")
    ids=sorted(k for k,v in agents.items() if v["type"] in TYPES)
    n=sum(o["type"] in TYPES for o in data("obstacles").values())
    instances=data("instances")
    frames=data("frames")
    area=len(ids)
    order={k:i for i,k in enumerate(ids)}
    matrix=np.full(((len(frames)+4)//5,area,3),np.nan)
    membership=0
    for f,frame in frames.items():
        j=round(frame["timestamp"]*25)
        if j%5:
            continue
        for key in frame["instances"]:
            info=instances[key]
            if info["agent_token"] in order:
                membership+=1
                require(info["frame_token"]==f,"frame consistency")
                c=order[info["agent_token"]]
                require(np.isnan(matrix[j//5,c,0]),"repeated row")
                matrix[j//5,c]=(*info["coords"],info["heading"])
    del instances,frames
    labels=np.zeros((len(matrix),area+n),np.int8)
    labels[:,:area]=np.where(np.isfinite(matrix[:,:,0]),3,4)
    d=matrix[2:,:,:2]-matrix[:-2,:,:2]
    normal=np.hypot(d[:,:,0],d[:,:,1])
    angle=np.arctan2(d[:,:,1],d[:,:,0])
    offset=np.abs((np.rad2deg(angle-matrix[1:-1,:,2])+180)%360-180)
    sub=labels[1:-1,:area]
    sub[(normal<.15*.4)&(sub!=4)]=0
    sub[(normal>=.4*.4)&(offset<=40)]=1
    sub[(normal>=.4*.4)&(offset>=140)]=-1
    require(int((labels[:,:area]!=4).sum())==membership,"membership")
    return labels,area,matrix[:,:,:2]


def partition(clock,stream,unit,flag):
    a=sorted((int(k),int(t),int(c)) for k,t,c in zip(stream[flag],clock[flag],unit[flag]))
    result=[]
    for key,chain in groupby(a,key=lambda x:x[0]):
        part=[]
        for _,t,c in chain:
            if part and t-part[-1][0]>2:
                if len(part)>=5:
                    result.append(part)
                part=[]
            part.append((t,c))
        if len(part)>=5:
            result.append(part)
    return result


def cardinality(actual,proposals,num,den):
    refs={u:j for j,row in enumerate(actual) for u in row}
    edges=[]
    for row in proposals:
        inter=Counter(refs[u] for u in row if u in refs)
        edges.append([k for k,i in inter.items() if i*den>=num*(len(actual[k])+len(row)-i)])
    owners={}
    def offer(j,seen):
        for i in edges[j]:
            if i not in seen:
                seen.add(i)
                if i not in owners or offer(owners[i],seen):
                    owners[i]=j
                    return True
        return False
    return sum(offer(j,set()) for j in range(len(edges)))


def recount(truth,agents,rows,source,trace,pred,methods,record,ref):
    require(np.all(truth[rows,source]!=4),"absent evidence")
    require(len(rows)==record["observations"],"row count")
    # The tuple (track,tick) must identify at most one detection.
    require(len(np.unique((trace.astype(np.int64)<<24)+rows))==len(rows),"duplication")
    expect=dict(n=len(ref),rev=int((truth==-1).sum()),fwd=int((truth==1).sum()),
                static=int((truth==0).sum()),uncertain=int((truth==3).sum()),
                tracks=len(np.unique(trace)),cars=agents,obstacles=truth.shape[1]-agents)
    require(all(v==record[k] for k,v in expect.items()),"reference disagreement")
    mapping=np.lexsort((rows,trace))
    adjacent=np.diff(trace[mapping])==0
    require(record["links"]==int(adjacent.sum()),"links")
    require(record["switches"]==int((adjacent&(np.diff(source[mapping])!=0)).sum()),"ID swaps")
    labels=truth[rows,source]
    for j,m in enumerate(methods):
        q=record["findings"][m]
        y=pred[:,j]
        candidates=partition(rows,trace,source,y==-1)
        require(q["pred"]==len(candidates),("proposed",m))
        for field,num,den in (("hit",3,10),("strict_hits",1,2)):
            require(q[field]==cardinality(ref,candidates,num,den),(field,m))
        require(q["mixed"]==sum(len({u[1] for u in a})>1 for a in candidates),"mixed")
        require(q["unknown"]==int((y==2).sum()),"unknown")
        truthmask=y[labels==-1]
        for key,value in (("withheld",2),("suppressed",0),("false_forward",1)):
            require(q[key]==int((truthmask==value).sum()),(m,key))
        require(q["samples"]["hit"]==int((truthmask==-1).sum()),"pointwise")
        require(q["samples"]["obstacle"]==int(((source>=agents)&(y==-1)).sum()),"obstacles")
        require(sum(q["samples"].values())==int((y==-1).sum()),"all points")


def recheck(phase):
    counts=read(store()/f"{phase}-counts.json")
    pin=read(REPORT/f"{phase}-seal.json")
    extra=phase=="test"
    if extra:
        scale=read(store()/"scale-counts.json")
        scale_pin=read(REPORT/"scale-seal.json")
    summary=Counter()
    for by_id,rec in counts.items():
        i=int(by_id)
        labels,n,mat=by_frame(i)
        raw=load_scene(i)
        require(np.array_equal(mat,raw.x[:,:n],equal_nan=True),"center ledgers")
        t,c=np.nonzero(labels==-1)
        ref=partition(t,c,c,np.full(len(c),True))
        summary["reference_episodes"]+=len(ref)
        summary["time_identity_cells"]+=labels.size
        summary["vehicle_frames"]+=np.count_nonzero(labels!=4)
        for a in rec:
            arm=pin["records"][by_id]["arms"][a]
            t,p,source,methods=arm_data(raw,i,a)
            runs=[(arm,locator(i,a),rec[a],methods)]
            if extra:
                for key in SCALE:
                    if key[0]==a:
                        x,_=transform(t,p,key[1])
                        lock=scale_pin["records"][by_id]["arms"][key]
                        require(fingerprint(t,x)==lock["input"],"unit transformation")
                        runs.append((lock,where(i,key),scale[by_id][key],COLS))
            for item,path,record,methods in runs:
                with np.load(path,allow_pickle=False) as cache:
                    tr,y=cache["tr"],cache["sign"]
                require(fingerprint(tr,y)==item["output"],"output hash")
                recount(labels,n,t,source,tr,y,methods,record,ref)
                summary["streams"]+=1
                summary["scored_arms"]+=len(methods)
        print("recount",i,"OK",flush=True)
        del raw,mat,labels
        gc.collect()
    return {k:int(v) for k,v in summary.items()}


def bootstrap():
    """Independent NumPy recount of the three decision intervals."""
    s=read(store()/"test-counts.json")
    z=read(store()/"scale-counts.json")
    rng=random.Random(41273)
    idx=(np.array([rng.random() for _ in range(240000)]).reshape(20000,12)*6).astype(int)
    idx[:,6:]+=6
    def scores(arm,method):
        vv=[(s if arm=="N" else z)[str(i)][arm] for i in TEST]
        nums=np.array([2*v["findings"][method]["hit"] for v in vv])
        den=np.array([v["n"]+v["findings"][method]["pred"] for v in vv])
        return nums[idx].sum(1)/den[idx].sum(1)
    reference=scores("N","M")
    main=read(store()/"test-results.json")["comparison"]
    units=read(store()/"scale-results.json")["changes"]["NZ"]
    probes=[(reference-scores("N",m),main[m]) for m in ["C","T"]]
    for values,q in probes+[(scores("NZ","M")-reference,units)]:
        lo,hi=np.percentile(values,[2.5,97.5])
        require(abs(q["lo"]-lo)<1e-12 and abs(q["hi"]-hi)<1e-12,"resampling")
    return dict(repetitions=20000,paired_intervals=3,tolerance=1e-12)


if __name__=="__main__":
    sys.addaudithook(guard)
    selection=sys.argv[1:]
    if selection==["dev"]:
        print(recheck("dev"))
    elif not selection:
        report=dict(dev=recheck("dev"),test=recheck("test"),statistics=bootstrap(),
                    result="verified",discrepancies=0)
        write(store()/"audit.json",report)
        print(report)
    else:
        raise ValueError("usage: python audit.py [dev]")
