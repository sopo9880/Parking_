"""Append-only endpoint accounting, independent links and counterfactual alarms."""
from collections import Counter,defaultdict
from dataclasses import dataclass
import numpy as np
from layer import independent, rects, overlap, additions, between, residual, match


def inside(boxes,zone):
    center = (boxes[:,:2]+boxes[:,2:])/2
    x,y,w,h = zone
    return np.flatnonzero(((center>=[x,y])&(center<=[x+w,y+h])).all(1))


def assign(truth, tracks, candidates, select):
    mat = overlap(truth[tracks], candidates[select])
    return {int(tracks[i]):int(select[j]) for i,j in match(mat,.5).items()}


@dataclass
class Side:
    truth: np.ndarray
    zone: list
    ids: list
    valid: bool
    tags: dict
    obs: np.ndarray
    new: np.ndarray
    obsmap: dict
    newmap: dict
    extras: np.ndarray


def endpoint(packet, label, method, cut):
    p = rects(packet["I"])
    raw = independent(packet[method],cut)
    q = additions(p,raw)
    gt = np.asarray([row[:4] for row in label["cars"]],float).reshape(-1,4)
    gt[:,2:] += gt[:,:2]
    gt = rects(gt)
    ids = [row[4] for row in label["cars"]]
    valid = all(isinstance(t,int) and t>0 for t in ids) and len(set(ids))==len(ids)
    zone = label["zone"]
    g,o,a,b = [inside(v,zone) for v in (gt,p,q,raw)]
    tags = {ids[i]:int(i) for i in g}
    base = assign(gt,g,p,o)
    left = [int(i) for i in g if i not in base]
    born = assign(gt,left,q,a)
    single = assign(gt,g,raw,b)
    side = Side(gt,zone,ids,valid,tags,p,q,base,born,a)
    small = {int(i) for i in g if np.prod(gt[i,2:]-gt[i,:2])<1024}
    counts = Counter(frames=1, gt=len(g), obs=len(o), correct=len(base),
                     single=len(b), single_ok=len(single), added=len(a), added_ok=len(born),
                     tiny=len(small), tiny_base=len(small & base.keys()),
                     tiny_added=len(small & born.keys()), tiny_single=len(small & single.keys()),
                     full_obs=len(p), full_single=len(raw), full_added=len(q),
                     far=0, off=0, repeat=0, competition=0)
    false_add = [int(i) for i in a if i not in set(born.values())]
    if false_add:
        all_iou = overlap(q[false_add],gt)
        for scores in all_iou:
            if scores[left].max(initial=0)>=.5:
                counts["competition"] += 1
            elif scores[g].max(initial=0)>=.5:
                counts["repeat"] += 1
            elif scores[g].max(initial=0)>=.1:
                counts["off"] += 1
            else:
                counts["far"] += 1
    return side,counts


def changes(now,old,base,aug):
    eligible = [j for t,j in now.tags.items() if t not in set(old.ids)]
    def unpaired(pred,assigned):
        sel = [j for j in inside(pred,now.zone) if j not in assigned]
        return set(assign(now.truth,eligible,pred,sel)),len(sel)
    a,n = unpaired(now.obs,base)
    b,m = unpaired(np.vstack((now.obs,now.new)),aug)
    return dict(gt=len(eligible), b_pred=n, b_tp=len(a), d_pred=m, d_tp=len(b),
                lost=len(a-b), gained=len(b-a))


def pair(old,now,full=True):
    if not (old.valid and now.valid):
        return Counter(skip=1)
    na,nb = old.newmap,now.newmap
    ties = between(old.new,now.new)
    ar = {j:old.ids[i] for i,j in na.items()}
    br = {j:now.ids[i] for i,j in nb.items()}
    ia,ib = set(old.extras),set(now.extras)
    same = old.tags.keys() & now.tags.keys()
    c = Counter(pairs=1,skip=0,same=len(same), neither=0, hit=0, only=0, detached=0, none=0,
                tiny_neither=0, tiny_hit=0, pred=0, different=0, unassigned=0,
                one_unassigned=0, both_unassigned=0, correct=0)
    for t in same:
        i,j = old.tags[t],now.tags[t]
        if i in old.obsmap or j in now.obsmap:
            continue
        c["neither"] += 1
        small = min(np.prod(a[2:]-a[:2]) for a in (old.truth[i],now.truth[j]))<1024
        c["tiny_neither"] += int(small)
        if i in na and j in nb:
            if ties.get(nb[j]) == na[i]:
                c["hit"] += 1
                c["tiny_hit"] += int(small)
            else:
                c["detached"] += 1
        elif i in na or j in nb:
            c["only"] += 1
        else:
            c["none"] += 1
    for y,x in ties.items():
        if x not in ia or y not in ib:
            continue
        c["pred"] += 1
        if x not in ar or y not in br:
            c["unassigned"] += 1
            c["both_unassigned" if x not in ar and y not in br else "one_unassigned"] += 1
        elif ar[x]!=br[y]:
            c["different"] += 1
        else:
            c["correct"] += 1
    if c["correct"] != c["hit"]:
        raise ValueError("one-to-one identity disagreement")
    del c["correct"]
    if full:
        base = between(old.obs,now.obs)
        combined = residual(old.obs,now.obs,old.new,now.new,base)
        for direction, values in (("in",changes(now,old,base,combined)),
                                  ("out",changes(old,now,set(base.values()),set(combined.values())))):
            c.update({direction+"_"+k:v for k,v in values.items()})
    return c


def score(part,labels,packets,method,cut,full=True):
    total, cams, days, sides = Counter(),defaultdict(Counter),defaultdict(Counter),{}
    def update(row,vals):
        total.update(vals)
        cams[row["cam"]].update(vals)
        days[row["day"]].update(vals)
    for uid,row in part["frames"].items():
        state, counts = endpoint(packets[row["pixel"]],labels[uid],method,cut)
        update(row, counts)
        sides[uid] = state
    for x,y in part["pairs"]:
        update(part["frames"][y], pair(sides[x],sides[y],full))
    return dict(total=total,cameras=dict(sorted(cams.items())),days=[days[k] for k in sorted(days)])
