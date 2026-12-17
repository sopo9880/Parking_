"""Compare sealed predictions to prior three-panel records, never facility-level totals."""
from collections import Counter, defaultdict
import json

from vault import load, read, check, verify, STORE
from cm_predict import unpack
from memory import np, ARMS, match, boxes, iou, parent_mask
from field import chunk
from score_series import references

RF_SHA = "30f581401d30a6755df61c5da88b1f53f64a5ca0612051e2c7d665e7a04e3053"


def counts(row, arm):
    return [len(unpack(p)[arm]) for p in row["panels"]]


def review(rows, refs, camera, tests):
    from points import assignments
    assert len(tests) == 42
    visits = set()
    out = defaultdict(Counter)
    for row in rows:
        for point, pts, label in tests.get(row["key"], []):
            visits.add(row["key"])
            assert pts == round(row["t"], 6)
            i = camera[point]
            arrays = unpack(row["panels"][i])
            for arm, data in arrays.items():
                out[arm][label] += 1
                if label != "OCCUPIED":
                    continue
                norm = (boxes(data)[:, :4]/[864, 486, 864, 486]).tolist()
                for d in (12, 20, 30):
                    hits, _ = assignments(norm, refs[str(i+1)]["points"], f"bottom{d}")
                    ok = point in hits
                    out[arm][f"near{d}"] += int(ok)
                    if d == 20:
                        if arm == "U":
                            uhit = ok
                        out[arm]["gained"] += int(ok and not uhit)
                        out[arm]["lost"] += int(not ok and uhit)
                        prefix = "D" if arm == "H" else "U"
                        out[arm]["from_added"] += int(arm not in ("D", "U") and ok and
                                                       hits[point]["index"] >= len(arrays[prefix]))
    assert visits == set(tests)
    assert all(out[arm]["OCCUPIED"] == 45 and out[arm]["near20"] == 39 for arm in ("U", "N"))
    return dict(out)


def corroboration(rows):
    """One weaker check against a different model. RF is not ground truth."""
    seal = read(check(STORE/"predictions/C960-site-seal.json", RF_SHA))
    path = check(STORE/"predictions/C960-site-private.jsonl", seal["predictions"])
    witness = {r["key"]:r["det"] for r in map(json.loads, path.read_bytes().splitlines())}
    assert len(witness) == 166
    seen = set()
    sums = {s:[Counter() for _ in range(3)] for s in ("N", "Q", "H")}
    for row in rows:
        ref = witness.get(row["key"])
        if ref is None:
            continue
        seen.add(row["key"])
        for i, (p, checked) in enumerate(zip(row["panels"], ref, strict=True)):
            r = boxes(checked)
            arrays = unpack(p)
            for arm in sums:
                pred = boxes(arrays[arm])
                b = boxes(arrays["D" if arm == "H" else "U"])
                extras = pred[len(b):]
                carry = len(match(pred, r)[0]) - len(match(b, r)[0])
                c = sums[arm][i]
                c.update(tested=1, added=len(extras), gained_matches=carry)
                for q in extras:
                    eligible = [k for k in range(len(b)) if parent_mask(q[None], b[k:k+1])[0]]
                    assert eligible
                    owner = max(eligible, key=lambda k:iou(q[None], b[k:k+1])[0, 0])
                    sc = iou(np.vstack([b[owner], q]), r)
                    count = len(match(np.vstack([b[owner], q]), r)[0])
                    c.update(parent=int((sc[0] >= .50).any()), small=int((sc[1] >= .50).any()),
                             distinct=int(count == 2), neither=int(count == 0))
    assert seen == set(witness)
    return sums


def shifts(obs, target, ref):
    actual = int(abs(obs-target).sum())
    costs = np.array([abs(ref + np.roll(obs-ref, k, axis=0) - target).sum() for k in range(1, len(ref))])
    return dict(n=len(costs), actual=actual, lo=costs.min(), median=np.median(costs), hi=costs.max(),
                strictly_won=(actual < costs).sum(), tied=(actual == costs).sum(),
                lost=(actual > costs).sum(), impossible=sum(int(np.any(ref+np.roll(obs-ref, k, axis=0) < 0))
                                                          for k in range(1, len(ref))))


def provenance(grid):
    out = []
    for j in range(3):
        c = Counter()
        proposals = []
        for r in grid:
            p = r["panels"][j]
            f = p["flags"]
            c.update(drop=f["drop"], fill=f["fill"], n=f["raw"], q=len(p["Q"]), h=len(p["H"]))
            for label in ("q", "h"):
                pair, assist, hold = f[label]
                c.update({label+"_pair":pair, label+"_assist":assist, label+"_hold":hold})
            proposals.extend(p["Q"])
        if proposals:
            items = boxes(proposals)
            ref = np.median(items, axis=0)
            sc = iou(items, ref[None])[:, 0]
            c.update(q_iou_median=float(np.median(sc).round(5)), q_iou_min=float(sc.min().round(5)),
                     within_half=int((sc >= .50).sum()))
        out.append(dict(c))
    return out


def jitter(a):
    d = np.diff(a, axis=0)
    return dict(steps=d.size, jumps=int((d != 0).sum()),
                returns=int(((d[1:] == -d[:-1]) & (d[1:] != 0)).sum()), motion=int(abs(d).sum()))


def run():
    rows = load("cm_site")
    grid = [r for r in rows if r["grid"] is not None]
    assert [r["grid"] for r in grid] == list(range(2461))
    times = np.array([r["grid"]/2-r["t"] for r in grid])
    assert -1e-8 <= times.min() <= times.max() < .05
    y, refs, cameras, tests = references()
    all_arrays = {k:np.array([counts(r, k) for r in grid], int) for k in ARMS}
    b = all_arrays["U"]
    # Count-only comparator: last five scheduled counts including the current frame.
    all_arrays["Med5"] = np.array([np.rint(np.median(b[max(0, i-4):i+1], axis=0))
                                   for i in range(len(b))], int)
    assert b[::20].shape == y.shape == (124, 3)
    hold = slice(30, 124)
    u, target = b[::20][hold], y[hold]
    cold = np.array([r["cold"] for r in grid[600::20]])
    z = dict(scheduled=len(grid), extra=len(rows)-len(grid), max_lag_ms=round(times.max()*1000, 3),
             runtime_ms=verify("cm_site")["p50_p95_ms"], hold={}, dev={}, jitter={},
             review=review(rows, refs, cameras, tests), rf=corroboration(rows),
             cold=chunk(cold, target, u), shifts={}, blocks={}, effects={},
             evidence=dict(hold=provenance(grid[600::20]), all=provenance(grid)))
    for arm, arr in all_arrays.items():
        x = arr[::20]
        h = x[hold]
        z["hold"][arm] = chunk(h, target, u)
        z["dev"][arm] = chunk(x[:30], y[:30], b[::20][:30])
        z["jitter"][arm] = jitter(arr)
        z["blocks"][arm] = [int(abs(h[ix]-target[ix]).sum()) for ix in np.array_split(np.arange(94), 6)]
        if arm in ("N", "Q", "F", "D", "H"):
            z["shifts"][arm] = shifts(h, target, u)
        if arm == "H":
            z["cold_different"] = int((cold != h).sum())
        delta, changed = np.diff(h, axis=0), np.diff(target, axis=0) != 0
        before = np.diff(u, axis=0) != 0
        z["effects"][arm] = dict(on=int((h > u).sum()), off=int((h < u).sum()),
                                  fixed=int((~changed & before & (delta == 0)).sum()),
                                  induced=int((~changed & ~before & (delta != 0)).sum()))
    for k, expected in (("U", (217, 108, 0)), ("N", (195, 129, 5))):
        w = z["hold"][k]
        assert (w["pooled"]["ae"], w["pooled"]["spurious"], w["triple"]) == expected
    return z
