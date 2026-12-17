"""Replay original public annotations with another assignment and counting implementation.

No imports from the candidate, score, alarm or model modules. We share pinned input I/O.
"""
from collections import defaultdict, Counter
from types import SimpleNamespace
import json
import tarfile
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.optimize import linear_sum_assignment

from data_ds import (TEST, HOME, le, roster, refs, read, fixed, sha, sig, dump, code, put, need, banks)

TRACE = Counter()


def original(parts):
    # Different extraction path than the streaming reader in SR01.
    need((HOME/"test-seal.json").is_file(), "freeze before audit")
    truth = refs(parts)
    grouped = defaultdict(dict)
    for k,g in parts.items():
        for uid, frame in g["frames"].items():
            grouped[frame["cam"]][int(uid)] = (frame["path"],truth[k][uid])
    for cam, wanted in grouped.items():
        digest = read(le.PRIOR/"split.json")["hash"][cam]
        with tarfile.open(fixed(le.archive(cam),digest)) as tar:
            one, = [p for p in tar if p.isfile() and p.name.endswith(".json")]
            source = json.load(tar.extractfile(one))
        images = {v["id"]:v for v in source["images"]}
        rows = defaultdict(list)
        for car in source["annotations"]:
            if car["image_id"] in wanted:
                need(car["category_id"]==1 and not car["iscrowd"],"annotation")
                rows[car["image_id"]].append([*car["bbox"],car.get("car_id"),car["area"]])
        for uid,(path,t) in wanted.items():
            need(images[uid]["file_name"]==path and images[uid]["annotationsRectangle"]==t["zone"]
                 and rows[uid]==t["cars"],"archive discrepancy")
            TRACE["images"]+=1
            TRACE["labels"]+=len(t["cars"])
        TRACE["archives"]+=1
        del source
    return truth


def xy(boxes):
    return np.asarray(boxes,dtype=np.float64).reshape(-1,4)


def region(boxes,window):
    x,y,w,h = window
    return [i for i,(l,t,r,b) in enumerate(boxes) if
            2*x<=l+r<=2*(x+w) and 2*y<=t+b<=2*(y+h)]


def ratios(a,b,contain=False):
    x,y,r,s = a.T
    u,v,p,q = b.T
    w = (np.minimum.outer(r,p)-np.maximum.outer(x,u)).clip(min=0)
    h = (np.minimum.outer(s,q)-np.maximum.outer(y,v)).clip(min=0)
    n,m = (r-x)*(s-y),(p-u)*(q-v)
    area = np.minimum.outer(n,m) if contain else np.add.outer(n,m)-w*h
    return w*h/area


def join(a,b,cut=.50):
    """Assign by sparse positive costs plus one private skip column per row."""
    nr,nc = len(a),len(b)
    if not nr or not nc:
        TRACE["empty"] += 1
        return {}
    q = ratios(a,b)
    i,j = np.where(q>=cut)
    rows = np.arange(nr)
    cost = np.r_[2.-q[i,j],np.full(nr,2.*nr+2.)]
    shape = (nr,nr+nc)
    mat = csr_matrix((cost,(np.r_[i,rows],np.r_[j,rows+nc])),shape=shape)
    u,v = min_weight_full_bipartite_matching(mat)
    z = {int(r):int(c) for r,c in zip(u,v) if c<nc}
    TRACE["sparse"] += 1
    if len(i)>len(z):
        # Check the sparse optimum and retain the primary ordering for tied optima only.
        ii,jj = linear_sum_assignment(np.where(q>=cut,-(min(nr,nc)+1+q),0.))
        alt = {int(r):int(c) for r,c in zip(ii,jj) if q[r,c]>=cut}
        need(len(alt)==len(z) and abs(sum(q[r,c] for r,c in alt.items())
             -sum(q[r,c] for r,c in z.items()))<1.e-9, "assignment objectives disagree")
        if z!=alt:
            TRACE["tiebreaks"]+=1
            z = alt
        TRACE["contested"]+=1
    return z


def frame(item,t,arm,cut):
    z = t["zone"]
    gt = xy([[x,y,x+w,y+h] for x,y,w,h,*_ in t["cars"]])
    tags = [c[4] for c in t["cars"]]
    g = region(gt,z)
    good = all(type(t)==int and t>0 for t in tags) and len(tags)==len(set(tags))
    a = xy(item["I"])
    b = xy([r[:4] for r in item[arm] if arm=="H" or r[4]>=cut])
    sel = ~((ratios(b,a)>=.35)|(ratios(b,a,True)>=.70)).any(1)
    c = b[sel]
    ia,ib,ic = [region(bs,z) for bs in (a,b,c)]
    first = join(gt[g],a[ia])
    left = [j for k,j in enumerate(g) if k not in first]
    second = join(gt[left],c[ic])
    raw = join(gt[g],b[ib])
    locations = {ic[j]:left[i] for i,j in second.items()}
    small = {j for j in g if (gt[j,2]-gt[j,0])*(gt[j,3]-gt[j,1])<1024}
    stats = Counter(frames=1,gt=len(g),obs=len(ia),correct=len(first),
                    single=len(ib),single_ok=len(raw),added=len(ic),added_ok=len(locations),
                    tiny=len(small),tiny_base=sum(g[k] in small for k in first),
                    tiny_single=sum(g[k] in small for k in raw),
                    tiny_added=len(small.intersection(locations.values())),
                    full_obs=len(a),full_single=len(b),full_added=len(c),
                    far=0,off=0,competition=0,repeat=0)
    for k in set(ic)-locations.keys():
        intersections = ratios(c[k:k+1],gt)[0]
        if any(intersections[j]>=.5 for j in left):
            stats["competition"] += 1
        elif any(intersections[j]>=.5 for j in g):
            stats["repeat"] += 1
        elif any(intersections[j]>=.1 for j in g):
            stats["off"] += 1
        else:
            stats["far"] += 1
    return SimpleNamespace(valid=good,anchors=a,cands=c,full=np.concatenate((a,c)),
                           positions={tags[j]:j for j in g}, remaining={tags[i] for i in left},
                           bound={k:tags[i] for k,i in locations.items()},clip=set(ic),zone=z,
                           small={tags[j] for j in small},gt=gt,tags=set(tags)),stats


def events(a,b,u,v):
    truth = [j for key,j in b.positions.items() if key not in a.tags]
    def evaluate(hyp,selected):
        unused = [i for i in region(hyp,b.zone) if i not in selected]
        return len(unused), set(join(b.gt[truth],hyp[unused]))
    old_n,good = evaluate(b.anchors,u)
    new_n,proposed = evaluate(b.full,v)
    return dict(gt=len(truth), b_pred=old_n,b_tp=len(good),d_pred=new_n,d_tp=len(proposed),
                lost=len(good-proposed),gained=len(proposed-good))


def compare(a,b):
    if not a.valid or not b.valid:
        return Counter(skip=1)
    misses = a.remaining & b.remaining
    small = (a.small|b.small) & misses
    one = set(a.bound.values())
    two = set(b.bound.values())
    c = Counter(pairs=1,skip=0,same=len(a.positions.keys() & b.positions.keys()),
                neither=len(misses),only=len(misses & (one^two)),
                none=len(misses-one-two),tiny_neither=len(small),pred=0,hit=0,tiny_hit=0,
                different=0,unassigned=0,both_unassigned=0,one_unassigned=0)
    ties = join(b.cands,a.cands,.3)
    for j,i in ties.items():
        if i not in a.clip or j not in b.clip:
            continue
        c["pred"]+=1
        x,y = a.bound.get(i),b.bound.get(j)
        if None in (x,y):
            c["unassigned"]+=1
            c["both_unassigned" if x is y else "one_unassigned"]+=1
        elif x!=y:
            c["different"]+=1
        else:
            c["hit"]+=1
            c["tiny_hit"]+=int(x in small)
    c["detached"]=len(misses & one & two)-c["hit"]
    baseline=join(b.anchors,a.anchors,.3)
    reserved=set(baseline.values())
    old = [i for i in range(len(a.full)) if i not in reserved]
    now = [j for j in range(len(b.full)) if j not in baseline]
    combined = set(baseline.items()) | {(now[k],old[v]) for k,v in join(b.full[now],a.full[old],.3).items()}
    for d,vals in [("in",events(a,b,set(baseline),{j for j,i in combined})),
                   ("out",events(b,a,reserved,{i for j,i in combined}))]:
        for label,value in vals.items():
            c[f"{d}_{label}"] = value
    return c


def checked(got,want):
    for key,v in want.items():
        if got[key]!=v:
            raise ValueError("aggregate mismatch "+key+":"+str((got[key],v)))
        TRACE["fields"]+=1
    need(set(got)==set(want),"missing fields")


def audit():
    cfg = read(HOME/"counts.json")
    need(cfg["seal"]==sha(HOME/"test-seal.json"), "wrong seal")
    seal = read(HOME/"test-seal.json")
    packets = read(fixed(HOME/"test-private.json",seal["private"]))
    groups = roster()
    labels = original(groups)
    sources = {k:groups[k] for k in TEST}
    for px,(i,h) in banks(sources).items():
        need(packets[px]["I"]==i and packets[px]["H"]==h, "prior changed")
        TRACE["base_frames"] += 1
    for k,part in sources.items():
        need(sig(dump(labels[k]))==cfg["references"][k],"labels changed")
        for arm,cut in cfg["cuts"].items():
            frames,days,cams,total = {},defaultdict(Counter),defaultdict(Counter),Counter()
            def add(row,stats):
                total.update(stats)
                days[row["day"]].update(stats)
                cams[row["cam"]].update(stats)
            for u,row in part["frames"].items():
                frames[u],values=frame(packets[row["pixel"]],labels[k][u],arm,cut)
                add(row,values)
            for x,y in part["pairs"]:
                add(part["frames"][y],compare(frames[x],frames[y]))
            source = cfg["data"][k][arm]
            checked(total,source["total"])
            for cam,record in cams.items():
                checked(record,source["cameras"][cam])
            for day,record in zip(sorted(days),source["days"],strict=True):
                checked(days[day],record)
            print(k,arm,total["hit"],total["pairs"],flush=True)
            TRACE["pair_arm"] += total["pairs"]
    put("audit.json", dict(code=code("audit_ds.py"),counts=sha(HOME/"counts.json"),
                           replay=TRACE,discrepancies=0))
    print(TRACE)


if __name__=="__main__":
    audit()
