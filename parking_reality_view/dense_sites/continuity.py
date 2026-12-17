"""Post-hoc failure decomposition only. Never infer a vacancy from a missing tag."""
from collections import Counter,defaultdict
import numpy as np
from data_ds import (HOME,TEST,read,need,roster,refs,put,code,sha,fixed)
from layer import independent,additions,overlap,between
from evaluate_ds import endpoint,pair,inside


def lengths(edges):
    ends=set(edges.values())
    need(len(ends)==len(edges), "not one to one")
    runs=[]
    for start in set(edges.keys())-ends:
        loc=start
        n=0
        while loc in edges:
            loc=edges[loc]
            n+=1
        runs.append(n)
    need(sum(runs)==len(edges),"cycle")
    return dict(links=sum(runs),runs=len(runs),longest=max(runs,default=0),
                single=runs.count(1),in_runs_of_4_or_more=sum(i for i in runs if i>=4),
                four_or_more=sum(i>=4 for i in runs))


def cause(side,packet,arm,cut):
    proposed=independent(packet[arm],None if cut is None else 0)
    selected=independent(packet[arm],cut)
    selected=selected[inside(selected,side.zone)]
    raw=proposed[inside(proposed,side.zone)]
    survivors=side.new[side.extras]
    states={}
    for tag,j in side.tags.items():
        if j in side.obsmap:
            continue
        if j in side.newmap:
            states[tag]="hit"
            continue
        mark=side.truth[j:j+1]
        for arr,key in ((raw,"unseen"),(selected,"score"),(survivors,"filter")):
            if overlap(mark,arr).max(initial=0)<.5:
                states[tag]=key
                break
        else:
            states[tag]="competition"
    return states


def explain(part,ref,bank,arm,cut,target):
    meta=part["frames"]
    sides,labels={},{}
    for uid,row in meta.items():
        p=bank[row["pixel"]]
        side,_=endpoint(p,ref[uid],arm,cut)
        sides[uid],labels[uid]=side,cause(side,p,arm,cut)
    events=defaultdict(Counter)
    tracks={"valid":{},"invalid":{}}
    by_cam={cam:{"valid":{},"invalid":{}} for cam in target["cameras"]}
    categories=Counter({k:0 for k in ("unseen","score","filter","competition","hit")})
    opportunities,solved=set(),set()
    def log(which,cam,src,dst):
        need(src not in tracks[which],"branch")
        tracks[which][src]=dst
        by_cam[cam][which][src]=dst
    for left,right in part["pairs"]:
        a,b=sides[left],sides[right]
        if not a.valid or not b.valid:
            continue
        row=meta[right]
        cam_day=row["cam"],row["day"]
        events[cam_day].update(pair(a,b))
        for tag in labels[left].keys() & labels[right].keys():
            opportunities.add((*cam_day,tag))
            categories.update((labels[left][tag],labels[right][tag]))
        ba={v:a.ids[k] for k,v in a.newmap.items()}
        bb={v:b.ids[k] for k,v in b.newmap.items()}
        for j,i in between(a.new,b.new).items():
            if i not in a.extras or j not in b.extras:
                continue
            same = i in ba and j in bb and ba[i]==bb[j]
            if same:
                solved.add((*cam_day,ba[i]))
            log("valid" if same else "invalid",row["cam"],(left,i),(right,j))
    sums=target["total"]
    need(len(tracks["valid"])==sums["hit"] and
         len(tracks["invalid"])==sums["pred"]-sums["hit"] and solved<=opportunities,
         "link recovery mismatch")
    need(sum(categories.values())==2*sums["neither"] and categories["hit"]==
         2*(sums["hit"]+sums["detached"])+sums["only"],"endpoint mismatch")
    points=Counter(cells=len(events)*2,small=0,more_false=0,any_loss=0,large_loss=0,
                   both_ok=0,any_fail=0,medium_fail=0,medium_total=0)
    for cell in events.values():
        for d in ("in_","out_"):
            n=cell[d+"gt"]
            fp=(cell[d+"d_pred"]-cell[d+"d_tp"])-(cell[d+"b_pred"]-cell[d+"b_tp"])
            bad=cell[d+"lost"]*100>n
            points["small"]+=int(n<20)
            points["more_false"]+=int(fp>0)
            points["any_loss"]+=int(cell[d+"lost"]>0)
            points["large_loss"]+=int(bad)
            points["both_ok"]+=int(not bad and fp<=0)
            points["any_fail"]+=int(bad or fp>0)
            points["medium_total"]+=int(n>=20)
            points["medium_fail"]+=int(n>=20 and (bad or fp>0))
    return dict(stages=categories,days=points,groups=len(opportunities),groups_with_hit=len(solved),
                links={k:lengths(graph) for k,graph in tracks.items()},
                by_camera={c:{k:lengths(graph) for k,graph in data.items()} for c,data in by_cam.items()})


def diagnostics():
    prior=read(HOME/"counts.json")
    need(sha(HOME/"test-seal.json")==prior["seal"],"changed predictions")
    packets=read(fixed(HOME/"test-private.json",read(HOME/"test-seal.json")["private"]))
    sel={k:p for k,p in roster().items() if k in TEST}
    gt=refs(sel)
    rows={}
    for k,group in sel.items():
        rows[k]={}
        for arm in ("D","H"):
            rows[k][arm]=explain(group,gt[k],packets,arm,prior["cuts"][arm],prior["data"][k][arm])
            print(k,arm,rows[k][arm]["stages"],rows[k][arm]["days"],flush=True)
    put("runs.json",dict(data=rows,counts=sha(HOME/"counts.json"),code=code("continuity.py")))


if __name__=="__main__":
    diagnostics()
