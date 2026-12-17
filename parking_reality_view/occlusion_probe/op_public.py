"""Independent annotated image and video comparisons; store no per-image rows in reports."""
from collections import Counter, defaultdict
from itertools import combinations
from op_replay import sealed
from op_inputs import save, OUT, cm
from op_core import boxes, np, iou, match, compose, ARMS
from op_field import funnel
from public_eval import filter_roi


def annotation_sets(domain, rows):
    if domain == "epfl":
        from score_series import labels
        return {("epfl", k):(v,None) for k,v in labels().items()}
    if domain == "noise":
        from cm_public import annotations
        return annotations(cm("cm_noise"))
    import detector_score as ds
    meta = ds.references()
    result = {}
    for r in rows:
        for name, _, _, gt, rect, rule, _ in ds.references_for(r, meta):
            if name in ("cnr", "ndis"):
                assert rect is None or rule == "center"
                k = (name,r["key"])
                assert k not in result
                result[k] = (filter_roi(gt,rect),rect)
    return result


def inside(arr, rect):
    if rect is None:
        return np.ones(len(arr), bool)
    mid = (arr[:, :2]+arr[:, 2:4])/2
    return ((mid >= rect[:2]) & (mid <= rect[2:])).all(axis=1)


def stat(pred, gt):
    tp, strict = (len(match(pred, gt, x)[0]) for x in (.50, .75))
    n, m = len(pred), len(gt)
    assert 0 <= strict <= tp <= min(n,m)
    return dict(n=1, tp=tp, tp75=strict, truth=m, pred=n,
                ae=abs(n-m), exact=int(n==m), joint=int(n==m==tp), joint75=int(n==m==strict))


def evidence(r, gt, roi, accepted):
    """Existing boxes own their matches first; never count the same label twice."""
    raw = boxes(r["base"])
    mask = inside(raw, roi)
    base = raw[mask]
    left, taken = match(base, gt)
    owners = set(np.flatnonzero(mask)[left].tolist())
    cand = [v for v in r["offers"] if not accepted or v["vote"]["P"]]
    arr = boxes([v["q"] for v in cand])
    keep = inside(arr, roi)
    q = arr[keep]
    picked = [c for c,ok in zip(cand, keep, strict=True) if ok]
    rest = np.delete(gt, taken, axis=0)
    credit, _ = match(q, rest)
    free = set(credit.tolist())
    overlap = iou(q, gt) >= .50
    paired = Counter()
    for j, v in enumerate(picked):
        nested = v["owner"] is not None
        supported = v["owner"] in owners
        distinct = supported and j in free
        if j in free:
            reason = "new"
        elif overlap[j, taken].any():
            reason = "already_owned"
        elif overlap[j].any():
            reason = "competition"
        else:
            reason = "no_box"
        paired.update({reason:1})
        paired.update(n=1, nested=int(nested), outside=int(not nested),
                      new_outside=int(j in free and not nested),
                      new_nested=int(j in free and nested), pair=int(distinct),
                      held_pair=int(distinct and not v["vote"]["P"]),
                      nested_unresolved=int(nested and not distinct),
                      owner_outside=int(nested and not mask[v["owner"]]),
                      same_target=int(nested and reason=="already_owned"),
                      supported_owner=int(supported))
    # Include zeroes explicitly. The free match count is a conservative lower bound.
    for k in ("n","nested","outside","new_outside","new_nested","pair","held_pair",
              "nested_unresolved","owner_outside","same_target","supported_owner",
              "already_owned","competition","no_box","new"):
        paired[k] += 0
    total = len(match(np.vstack((base, q)),gt)[0])-len(left)
    assert paired["pair"] <= paired["new"] <= total <= len(q)
    paired.update(joint_gain=total, reassigned=total-paired["new"],
                  omitted_roi=int((~keep).sum()), images_with_pair=int(paired["pair"]>0))
    return paired


def ratios(v):
    size = v["pred"]+v["truth"]
    assert size > 0
    return dict(v, f1=round(2*v["tp"]/size,8), f175=round(2*v["tp75"]/size,8),
                mae=round(v["ae"]/v["n"],8))


def bootstrap(units):
    """Within-domain paired resampling. A camera/day (CNR), clip (EPFL), source photo, or four-photo transfer block is a unit."""
    rng = np.random.default_rng(20261217)
    n = len(units)
    ids = rng.integers(0, n, size=(10000,n))
    def draws(arm):
        x = np.array([[u[arm][k] for k in ("tp","pred","truth","ae","n")] for u in units], int)
        tp, pred, truth, ae, size = np.einsum("ij,jk->ik",
            np.array([np.bincount(row,minlength=n) for row in ids]), x).T
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.array([200*tp/(pred+truth), ae/size])
    delta = draws("P")-draws("B")
    return dict(units=n, finite=int(np.isfinite(delta).all(axis=0).sum()),
                f1_pp=np.nanpercentile(delta[0], [2.5,50,97.5]).round(6),
                mae=np.percentile(delta[1], [2.5,50,97.5]).round(6))


def summarize(domain, rows, refs):
    sums, evidence_sums, subjects = defaultdict(Counter), defaultdict(Counter), set()
    paired = defaultdict(lambda:defaultdict(Counter))
    timing, periods, jitter = defaultdict(dict), defaultdict(list), defaultdict(Counter)
    witnesses = defaultdict(set)
    selected = []
    for r in rows:
        key = (r["source"],r["key"])
        if key not in refs:
            continue
        subjects.add(key)
        selected.append(r)
        gt, roi = refs[key]
        if domain == "epfl":
            unit = r["scene"]
        elif domain == "transfer":
            unit = r["source"],r["block"]
        elif r["source"] == "cnr" and domain == "static":
            unit = tuple(r["key"].split("/")[:2])
        else:
            unit = key
        series = compose(r)
        recent = {}
        for a, arr in series.items():
            pred = filter_roi(arr,roi)
            v = stat(pred,gt)
            sums[a].update(v)
            paired[unit][a].update(v)
            recent[a] = v
        for arm, flag in (("All",False),("P",True)):
            support = evidence(r, gt, roi, flag)
            evidence_sums[arm].update(support)
            for j in ("new","pair","same_target"):
                if support[j]:
                    witnesses[arm,j].add(key)
            assert support["joint_gain"] == recent[arm]["tp"]-recent["B"]["tp"]
        if domain == "epfl":
            timing[r["grid"]][r["scene"]] = recent
            periods[r["scene"]].append((r["grid"],recent))
        if domain == "noise":
            periods[key].append((r["index"],recent))
    triples = defaultdict(Counter)
    for views in timing.values():
        for trio in combinations(views.values(),3):
            for a in ARMS:
                triples[a].update(n=1, exact=int(all(x[a]["exact"] for x in trio)),
                                  joint=int(all(x[a]["joint"] for x in trio)))
    for observations in periods.values():
        seq = sorted(observations)
        for (t,x), (t2,y) in zip(seq, seq[1:]):
            if t2 != t+1:
                continue
            change = y["B"]["truth"]-x["B"]["truth"]
            for a in ARMS:
                delta = y[a]["pred"]-x[a]["pred"]
                jitter[a].update(n=1, stationary=int(change==0), spurious=int(change==0 and delta!=0),
                                 correct_delta=int(change!=0 and delta==change),
                                 reversed=int(change*delta<0), omitted=int(change!=0 and delta==0))
    for a,v in evidence_sums.items():
        for j in ("new","pair","same_target"):
            v["originals_"+j] = len(witnesses[a,j])
    result = dict(frames=len(rows), labeled=len(selected), sources=len(subjects),
                  scores={a:ratios(v) for a,v in sums.items()}, evidence=evidence_sums,
                  offer_stages=funnel(selected), interval=bootstrap(list(paired.values())))
    if times := dict(jitter):
        result["transitions"] = times
    if triples:
        assert triples["B"]["n"] == 1798
        result["triples"] = triples
    return result


def run(domain):
    rows = sealed(domain)
    refs = annotation_sets(domain, rows)
    if domain == "epfl":
        pools = dict(epfl=rows)
    elif domain == "noise":
        pools = {s:[r for r in rows if r["group"] == s] for s in ("case","control","fresh")}
    else:
        pools = {d+"_"+s:[r for r in rows if r["source"]==d and r["group"]==s]
                 for d in ("cnr","ndis") for s in ("rest","selected")}
    out = {s:summarize(domain,rr,refs) for s,rr in pools.items()}
    assert sum(v["frames"] for v in out.values()) == len(rows)
    if domain == "noise":
        assert sum(v["labeled"] for v in out.values()) == 2604
        assert out["case"]["evidence"]["All"]["n"] == 307
    if domain == "epfl":
        assert out["epfl"]["labeled"] == 649
    return out


if __name__ == "__main__":
    import sys
    tag, = sys.argv[1:]
    report = run(tag)
    save(OUT / (tag+"-summary.json"), report, True)
    for s, obj in report.items():
        print(s, obj["labeled"], "B/P F1:", [obj["scores"][m]["f1"] for m in ("B","P")],
              "P addition:", obj["evidence"]["P"], flush=True)
