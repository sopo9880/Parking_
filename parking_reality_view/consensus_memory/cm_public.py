"""Independent material: EPFL continuous views and fixed-scene photometric perturbations."""
from collections import Counter, defaultdict
from itertools import combinations

from vault import PRIOR, load, read
from memory import ARMS, boxes, match, np
from cm_predict import unpack
from public_eval import item, filter_roi
from score_series import labels


def frames(panel, roi=None):
    return {a:filter_roi(boxes(data), roi) for a, data in unpack(panel).items()}


def assess(preds, gt):
    values = {}
    for arm, pred in preds.items():
        n, m = len(pred), len(gt)
        tp, hi = (len(match(pred, gt, t)[0]) for t in (.5, .75))
        assert hi <= tp <= min(n, m)
        v = values[arm] = item(n, m, tp, hi)
        u = values["U"]
        v.update(gain=int(tp > u["tp"]), loss=int(tp < u["tp"]),
                 joint_gain=int(v["joint"] > u["joint"]), joint_loss=int(v["joint"] < u["joint"]),
                 fewer=int(v["ae"] < u["ae"]), more=int(v["ae"] > u["ae"]))
    return values


def measures(v):
    def safe(a, b):
        return round(a/b, 8) if b else None
    return dict(v, precision=safe(v["tp"], v["pred"]), recall=safe(v["tp"], v["truth"]),
                f1=safe(2*v["tp"], v["pred"]+v["truth"]), mae=round(v["ae"]/v["n"], 6))


def collapse(sums):
    return {name:{arm:measures(v) for arm, v in group.items()} for name, group in sums.items()}


def external():
    gt = labels()
    frames_by_time = defaultdict(dict)
    totals = defaultdict(lambda: defaultdict(Counter))
    rows = load("cm_epfl")
    for r in rows:
        if r["key"] not in gt:
            continue
        values = assess(frames(r["panels"][0]), gt[r["key"]])
        frames_by_time[r["grid"]][r["scene"]] = values
        for arm, item_ in values.items():
            totals["all"][arm].update(item_)
            totals["cam"+r["scene"]][arm].update(item_)
    groups = defaultdict(Counter)
    for views in frames_by_time.values():
        for combo in combinations(views.values(), 3):
            for a in ARMS:
                groups[a].update(n=1, exact=int(all(v[a]["exact"] for v in combo)),
                                 joint=int(all(v[a]["joint"] for v in combo)))
    assert len(rows) == 726 and totals["all"]["H"]["n"] == 649 and groups["H"]["n"] == 1798
    return dict(observed=len(rows), unavailable=len(rows)-totals["all"]["H"]["n"],
                results=collapse(totals), triples=dict(groups))


def annotations(rows):
    import detector_score as ds
    import pklot
    refs = ds.references()
    wanted = {(r["source"], r["key"]) for r in rows}
    records = {}
    for r in read(PRIOR / "static.json"):
        if (r["source"], r["key"]) not in wanted:
            continue
        for name, _, _, gt, rect, rule, _ in ds.references_for(r, refs):
            if name not in {"cnr", "ndis"}:
                continue
            assert rect is None or rule == "center"
            k = (name, r["key"])
            assert k not in records
            records[k] = (filter_roi(gt, rect), rect)
    for name in pklot.PK_SOURCES:
        ids = {int(key) for n, key in wanted if name == n}
        assert len(ids) == 24
        raw_labels = pklot.subset_targets(name, ids)
        for m in pklot.metadata(name):
            if m["id"] not in ids:
                continue
            x, y, w, h = m["annotationsRectangle"]
            rect = np.array([x, y, x+w, y+h])
            gt = np.array(raw_labels[m["id"]], float).reshape(-1, 4)
            records[name, str(m["id"])] = (filter_roi(gt, rect), rect)
    assert set(records) <= wanted
    assert all(n == "ndis" for n, _ in wanted-set(records))
    return records


def changes(arr):
    return sum(int(a != b) for a, b in zip(arr[:-1], arr[1:], strict=True))


def stress():
    rows = load("cm_noise")
    labeled = annotations(rows)
    sums = defaultdict(lambda: defaultdict(Counter))
    jitter = defaultdict(lambda: defaultdict(Counter))
    samples = defaultdict(Counter)
    sources = defaultdict(lambda: defaultdict(Counter))
    for r in rows:
        group = r["group"]
        k = (r["source"], r["key"])
        assert len(r["steps"]) == 21
        samples[group].update(scenes=1, labeled=int(k in labeled))
        full = [unpack(x) for x in r["steps"]]
        times = {a:changes([len(p[a]) for p in full]) for a in ARMS}
        for a in ARMS:
            d = times[a]
            jitter[group][a].update(steps=20, spurious=d, changed_scenes=int(d > 0),
                                    fewer=int(d < times["U"]), more=int(d > times["U"]))
        if k not in labeled:
            continue
        gt, roi = labeled[k]
        obs = [assess(frames(x, roi), gt) for x in r["steps"]]
        local = {}
        for a in ARMS:
            totals = local[a] = Counter()
            for t in obs:
                totals.update(t[a])
            totals.update(steps=20, spurious=changes([t[a]["pred"] for t in obs]))
            b = local["U"]
            totals.update(scenes=1, scene_jitter_gain=int(totals["spurious"] < b["spurious"]),
                          scene_jitter_loss=int(totals["spurious"] > b["spurious"]),
                          scene_tp_gain=int(totals["tp"] > b["tp"]),
                          scene_tp_loss=int(totals["tp"] < b["tp"]),
                          scene_ae_gain=int(totals["ae"] < b["ae"]),
                          scene_ae_loss=int(totals["ae"] > b["ae"]))
            sums[group][a].update(totals)
            sources[r["source"]+"_"+group][a].update(totals)
    assert [samples[g]["scenes"] for g in ("case", "control", "fresh")] == [30, 30, 72]
    return dict(samples=samples, all_views=jitter, results=collapse(sums), by_source=collapse(sources))
