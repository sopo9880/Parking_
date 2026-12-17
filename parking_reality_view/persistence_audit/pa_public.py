"""Score frozen outputs against annotation boxes. Rows, labels and patches stay local."""
from collections import Counter, defaultdict
from itertools import combinations
from pa_io import WORK, save, np, fresh
from pa_predict import forecast
from pa_core import boxes, iou, match, compare
from op_public import stat, ratios, inside, annotation_sets, filter_roi


def new_labels(rows):
    import pklot
    result = {}
    for s in pklot.PK_SOURCES:
        ids = {int(r["key"]) for r in rows if r["source"]==s}
        assert len(ids)==144
        truth = pklot.subset_targets(s,ids)
        for item in pklot.metadata(s):
            if item["id"] not in ids:
                continue
            left,top,w,h = item["annotationsRectangle"]
            rect = np.array([left,top,left+w,top+h])
            gt = np.asarray(truth[item["id"]],float).reshape(-1,4)
            result[s,str(item["id"])] = filter_roi(gt,rect),rect
    assert len(result)==432
    return result


def effect(r, gt, roi):
    """Account for deferred and added boxes separately; compute direct and re-assigned credit."""
    ref = boxes(r["arms"]["R"])
    cand = boxes(r["arms"]["T"])
    kept = np.delete(ref,r["trace"]["deferred"],axis=0)
    assert np.array_equal(cand[:len(kept)],kept)
    orig, now, added = [filter_roi(x,roi) for x in (ref,kept,cand[len(kept):])]
    _, before = match(orig,gt)
    _, same = match(now,gt)
    _, final = match(np.vstack((now,added)),gt)
    left = np.delete(gt,same,axis=0)
    hits = match(added,left)[0]
    touched = (iou(added,gt)>=.50).any(axis=1)
    refused = len(orig)-len(now)
    lost = len(before)-len(same)
    new = len(final)-len(same)
    assert 0<=lost<=refused and len(hits)<=new<=len(added)
    return dict(deferred=refused,lost=lost,held=len(added),credit=len(hits),gain=new,
                reassigned=new-len(hits),overlap_competition=int(touched.sum())-len(hits),
                no_match=int((~touched).sum()))


def jitter(prev, now):
    change = now["truth"]-prev["truth"]
    obs = now["pred"]-prev["pred"]
    return dict(n=1,stationary=int(change==0),changed=int(change!=0),
                spurious=int(change==0 and obs!=0),correct_delta=int(change!=0 and obs==change),
                unchanged_prediction=int(change!=0 and obs==0),reversed=int(change*obs<0),
                delta_ae=abs(change-obs))


def intervals(units):
    rng = np.random.default_rng(20261217)
    names = sorted(units)
    strata = sorted({s for s,d in names})
    samples = []
    for s in strata:
        subset = [j for j,k in enumerate(names) if k[0]==s]
        samples.append(rng.choice(subset,size=(10000,len(subset))))
    ids = np.concatenate(samples,axis=1)
    def draws(arm):
        x = np.array([[units[k][arm][c] for c in
                       ("tp","tp75","pred","truth","ae","n","spurious","stationary","joint")]
                      for k in names])
        tp, tp75, p, m, ae, n, false, same, joint = x[ids].sum(axis=1).T
        return {"f1":2*tp/(p+m),"f175":2*tp75/(p+m),"mae":ae/n,"joint_rate":joint/n,
                "false_rate":np.divide(false,same,out=np.full(len(same),np.nan),where=same>0)}
    r,t = draws("R"),draws("T")
    return dict(clusters=len(names), strata=len(strata),
                delta={k:np.nanpercentile(t[k]-v,[2.5,50,97.5]).round(7).tolist() for k,v in r.items()},
                valid_false_rate=int(np.isfinite(r["false_rate"]).sum()))


def challenge(seq):
    """Would a stable two-frame anchor still point to ANY annotated position now?"""
    result = Counter({k:0 for k in ("persistent","persistent_pass","clear","clear_pass",
                                     "ambiguous","ambiguous_pass","eligible","proposed")})
    for t, cur in enumerate(seq):
        if t<2 or cur is None or seq[t-1] is None or seq[t-2] is None:
            continue
        a, b = seq[t-2:t]
        for i,j,ok in cur["proposals"]:
            result["proposed"] += 1
            if i not in b["supported"] or j not in a["supported"]:
                continue
            q = b["obs"][i:i+1]
            if not inside(q,cur["roi"])[0]:
                continue
            best = iou(q,cur["gt"]).max(initial=0.)
            bucket = "persistent" if best>=.50 else "clear" if best<.20 else "ambiguous"
            result["eligible"] += 1
            result[bucket] += 1
            result[bucket+"_pass"] += int(ok)
    return result


def run(subject):
    rows = forecast(subject)
    if subject == "fresh":
        extra = fresh()
        assert {(v["source"],v["key"]) for v in rows}=={(v["source"],v["key"]) for v in extra}
        refs = new_labels(rows)
    else:
        refs = annotation_sets("epfl",rows)
    stats, changes, window = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    units = defaultdict(lambda:defaultdict(Counter))
    timing, triples, accounting = defaultdict(list),defaultdict(Counter),Counter()
    sources = defaultdict(lambda:defaultdict(Counter))
    for r in rows:
        seq = window[r["unit"]]
        key = (r["source"],r["key"])
        if key not in refs:
            seq.append(None)
            continue
        group = (r["source"],r["day"] if subject=="fresh" else r["unit"])
        gt,roi = refs[key]
        scores = {}
        for a,x in r["arms"].items():
            pred = filter_roi(boxes(x),roi)
            values = stat(pred,gt)
            scores[a] = values
            stats[a].update(values)
            sources[r["source"]][a].update(values)
            units[group][a].update(values)
            if seq and seq[-1] is not None:
                trans = jitter(seq[-1]["scores"][a],values)
                changes[a].update(trans)
                # Only transition-specific keys; do not increment the number of frames.
                units[group][a].update({k:trans[k] for k in ("spurious","stationary")})
        accounting.update(effect(r,gt,roi))
        obs = boxes(r["arms"]["R"])
        mask = inside(obs,roi)
        indices = np.flatnonzero(mask)[match(obs[mask],gt)[0]]
        seq.append(dict(scores=scores,obs=obs,supported=set(indices.tolist()),
                        gt=gt,roi=roi,proposals=r["challenges"]))
        if subject=="epfl":
            timing[r["grid"]].append(scores)
    for series in timing.values():
        for trio in combinations(series,3):
            for a in stats:
                triples[a].update(n=1,exact=int(all(x[a]["exact"] for x in trio)),
                                  joint=int(all(x[a]["joint"] for x in trio)))
    risk = Counter()
    for seq in window.values():
        risk.update(challenge(seq))
    assert stats["R"]["n"] == (649 if subject=="epfl" else 432)
    assert stats["R"]["tp"]-accounting["lost"]+accounting["gain"] == stats["T"]["tp"]
    assert stats["R"]["pred"]-accounting["deferred"]+accounting["held"] == stats["T"]["pred"]
    assert risk["eligible"] == risk["persistent"]+risk["clear"]+risk["ambiguous"]
    result = dict(frames=len(rows),labeled=stats["R"]["n"],series=len(window),
                  scores={a:ratios(v) for a,v in stats.items()},transitions=changes,triples=triples,
                  per_source={s:{a:ratios(v) for a,v in by_arm.items()}
                              for s,by_arm in sources.items()} if subject=="fresh" else {},
                  exposure=risk,changes=accounting,intervals=intervals(units))
    if subject=="epfl":
        assert triples["R"]["n"]==1798 and changes["B"]["n"]==637
        assert stats["B"]["ae"]==915 and changes["B"]["spurious"]==86
    else:
        assert len(window)==72 and changes["R"]["n"]==360
        result["spacing"] = dict(min_seconds=min(v["gap"] for v in extra if v["gap"]),
                                 max_seconds=max(v["gap"] for v in extra))
    return result


if __name__ == "__main__":
    for subject in ("epfl","fresh"):
        report = run(subject)
        print(subject,"frames",report["frames"],flush=True)
        save(WORK/(subject+"-score.json"),report,True)
        for a,v in report["scores"].items():
            tr = report["transitions"][a]
            print(a, v["ae"], v["f1"], v["f175"], v["exact"], v["joint"], tr["spurious"],
                  tr["stationary"],tr["correct_delta"],tr["changed"],report["triples"].get(a,{}))
        for k in ("exposure","changes","intervals"):
            print(k,report[k])
