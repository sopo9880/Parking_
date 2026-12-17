"""Score boxes only inside the prior annotation domain; never treat missing labels as empty."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations

from common import WORK, consume, read, save
from fusion import np, match, boxes, ARMS, STATIC
from companion import NEST


def filter_roi(b, window):
    if window is None:
        return b
    center = (b[:, :2] + b[:, 2:4]) / 2
    return b[((center >= window[:2]) & (center <= window[2:])).all(axis=1)]


def cases(subject):
    """Each yield: public stratum, private identity, label boxes, filtered predictor boxes."""
    consume("probe")
    nested = read(WORK / "nested.json")
    if subject == "pk":
        import pklot
        rows = read(WORK / "pk.json")
        for name in pklot.PK_SOURCES:
            rows_cam = {int(r["key"]): r for r in rows if r["source"] == name}
            assert len(rows_cam) == 120
            labels = pklot.subset_targets(name, set(rows_cam))
            for m in pklot.metadata(name):
                if m["id"] not in rows_cam:
                    continue
                r = rows_cam[m["id"]]
                x, y, w, h = m["annotationsRectangle"]
                rect = np.array([x, y, x+w, y+h])
                r["arms"].update({s: v[0] for s, v in nested[name][r["key"]].items()})
                obs = {s: filter_roi(boxes(v), rect) for s, v in r["arms"].items()}
                yield name, r["key"], filter_roi(np.array(labels[m["id"]], float).reshape(-1, 4), rect), obs
    elif subject == "static":
        import detector_score as ds
        refs = ds.references()
        for r in read(WORK / "static.json"):
            for name, _, _, gt, rect, rule, _ in ds.references_for(r, refs):
                if name not in {"cnr", "ndis"}:
                    continue
                assert rect is None or rule == "center"
                r["arms"].update({s: v[0] for s, v in nested[name][r["key"]].items()})
                obs = {s: filter_roi(boxes(v), rect) for s, v in r["arms"].items()}
                yield name, r["key"], filter_roi(gt, rect), obs
    elif subject == "epfl":
        from score_series import labels
        truth = labels()
        for r in read(WORK / "epfl.json"):
            if r["key"] not in truth:
                continue
            r["arms"].update(nested["epfl"][r["key"]])
            obs = {s: boxes(v[0]) for s, v in r["arms"].items()}
            yield "epfl", (r["grid"], r["scene"]), truth[r["key"]], obs
    else:
        raise ValueError(subject)


def measures(counts):
    z = dict(counts)
    z.update(precision=round(z["tp"]/z["pred"], 8), recall=round(z["tp"]/z["truth"], 8),
             f1=round(2*z["tp"]/(z["pred"]+z["truth"]), 8), mae=round(z["ae"]/z["n"], 6))
    return z


def item(n, m, hits, hits75):
    return dict(n=1, pred=n, truth=m, tp=hits, tp75=hits75, extra=n-hits, missed=m-hits,
                ae=abs(n-m), joint=int(n == m == hits), exact=int(n == m),
                wrong_at_exact=int(n == m != hits), joint75=int(n == m == hits75))


def run(subject):
    consume("pk" if subject == "pk" else "vr")
    sums = defaultdict(lambda: defaultdict(Counter))
    triples = defaultdict(lambda: defaultdict(dict))
    for name, key, gt, arms in cases(subject):
        baseline = "U" if name == "epfl" else "S"
        vals = {}
        for arm, pred in arms.items():
            tp = len(match(pred, gt)[0])
            tp75 = len(match(pred, gt, .75)[0])
            vals[arm] = item(len(pred), len(gt), tp, tp75)
        for arm, row in vals.items():
            b = vals[baseline]
            row.update(gained_joint=int(row["joint"] > b["joint"]), lost_joint=int(row["joint"] < b["joint"]),
                       fewer_errors=int(row["ae"] < b["ae"]), more_errors=int(row["ae"] > b["ae"]))
            sums[name][arm].update(row)
            if subject == "pk":
                sums["pk"][arm].update(row)
            if subject == "epfl":
                triples[arm][key[0]][key[1]] = row
    out = {name: {k: measures(v) for k, v in values.items()} for name, values in sums.items()}
    for name, group in out.items():
        n = {"pk": 360, "cnr": 1407, "ndis": 142, "epfl": 649}.get(name, 120)
        assert set(group) == set(ARMS if subject == "epfl" else STATIC) | set(NEST)
        assert all(v["n"] == n for v in group.values())
        for arm, v in group.items():
            if arm in NEST:
                b = group["U" if name == "epfl" else "S"]
                print(name, arm, "additional", v["pred"]-b["pred"], "matches", v["tp"]-b["tp"], "joint", v["joint"])
    if subject == "epfl":
        out["epfl_triples"] = {}
        for arm, frames in triples.items():
            c = Counter()
            for views in frames.values():
                for group in combinations(views.values(), 3):
                    c.update(n=1, exact=int(all(v["exact"] for v in group)),
                             joint=int(all(v["joint"] for v in group)))
            out["epfl_triples"][arm] = dict(c)
    save(WORK / f"{subject}_scores.json", out, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("subject", choices=("pk", "static", "epfl"))
    run(parser.parse_args().subject)
