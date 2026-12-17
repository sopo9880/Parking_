"""Post-seal field scoring: do not use the human records in fusion."""
from collections import Counter, defaultdict

from common import WORK, consume, read, save
from fusion import ARMS, boxes, np
from companion import NEST
from score_series import references


def error(pred, ref, base):
    e, b = pred-ref, base-ref
    delta, target = np.diff(pred, axis=0), np.diff(ref, axis=0)
    changed = target != 0
    return dict(n=e.size, ae=int(abs(e).sum()), mae=round(float(abs(e).mean()), 6),
                exact=int((e == 0).sum()), under=int((e < 0).sum()), over=int((e > 0).sum()),
                better=int((abs(e) < abs(b)).sum()), worse=int((abs(e) > abs(b)).sum()),
                gained_exact=int(((e == 0) & (b != 0)).sum()), lost_exact=int(((e != 0) & (b == 0)).sum()),
                steps=target.size, changed=int(changed.sum()), delta_ae=int(abs(delta-target).sum()),
                sign=int((delta*target > 0).sum()), exact_change=int(((target == delta) & changed).sum()),
                reversed=int((delta*target < 0).sum()), missed=int(((delta == 0) & changed).sum()),
                spurious=int(((delta != 0) & ~changed).sum()))


def chunk(x, y, u):
    triples = (x == y).all(axis=1)
    previous = (u == y).all(axis=1)
    totals = x.sum(axis=1) == y.sum(axis=1)
    return dict(times=len(x), triple=int(triples.sum()), total_only=int((totals & ~triples).sum()),
                exact_sum=int(totals.sum()), added_triples=int((triples & ~previous).sum()),
                lost_triples=int((previous & ~triples).sum()), pooled=error(x, y, u),
                panels=[error(*group) for group in zip(x.T, y.T, u.T, strict=True)])


def attribution(pred, base, ref):
    assert np.all(pred >= base)
    additions = pred - base
    closing = np.minimum(np.maximum(ref - base, 0), additions)
    excess = additions - closing
    assert (abs(base - ref) - abs(pred - ref)).sum() == closing.sum() - excess.sum()
    return dict(added=additions.sum(), deficit_filled=closing.sum(), excess=excess.sum(),
                excess_on_previously_exact=excess[base == ref].sum(),
                touched=int((additions > 0).sum()))


def run():
    vr = consume("vr")
    rows = read(WORK / "site.json")
    consume("probe")
    probe = read(WORK / "nested.json")["site"]
    y, refs, camera, tests = references()
    from points import assignments
    points, add_hits, counts, used = defaultdict(Counter), defaultdict(Counter), defaultdict(list), set()
    lag = []
    for row in rows:
        k, tests_now = row["grid"], tests.get(row["key"], [])
        if k is not None:
            assert k == len(lag)
            lag.append(k/2 - row["t"])
        if tests_now:
            used.add(row["key"])
        if k is not None and k % 20 == 0 or tests_now:
            row["arms"].update(probe[row["key"]])
        for arm, panels in row["arms"].items():
            if k is not None and (arm in ARMS or k % 20 == 0):
                counts[arm].append(list(map(len, panels)))
            for p, pts, label in tests_now:
                assert pts == round(row["t"], 6)
                points[arm][label] += 1
                if label != "OCCUPIED":
                    continue
                i = camera[p]
                raw = (boxes(panels[i])[:, :4] / [864, 486, 864, 486]).tolist()
                for d in (12, 20, 30):
                    hits, _ = assignments(raw, refs[str(i+1)]["points"], f"bottom{d}")
                    points[arm][f"near{d}"] += int(p in hits)
                    if arm in ("T", "J", "A+", "I+", *NEST) and p in hits:
                        add_hits[arm][f"added_hit{d}"] += int(hits[p]["index"] >= len(row["arms"]["U"][i]))
    assert used == set(tests) and len(used) == 42 and len(lag) == 2461
    assert -1e-8 <= min(lag) <= max(lag) < .05
    grid = {k: np.asarray(v, int) for k, v in counts.items()}
    baseline = grid["U"][::20]
    assert y.shape == baseline.shape == (124, 3)
    out = dict(dev={}, hold={}, all={}, review={}, stream={}, contribution={},
               sync=dict(ticks=len(lag), off_grid=len(rows)-len(lag), max_gap_ms=round(max(lag)*1000, 3),
                         review_frames=len(used), runtime=vr["runtime"]["site"]))
    for arm in (*ARMS, *NEST):
        a = grid[arm]
        pred = a[::20] if arm in ARMS else a
        assert pred.shape == y.shape
        out["review"][arm] = dict(**points[arm], **add_hits[arm])
        for split, sl in (("dev", slice(0, 30)), ("hold", slice(30, None)), ("all", slice(None))):
            out[split][arm] = chunk(pred[sl], y[sl], baseline[sl])
        if arm in ARMS:
            delta = np.diff(a, axis=0)
            out["stream"][arm] = dict(steps=delta.size, jumps=(delta != 0).sum(),
                                      one_tick_return=((delta[1:] == -delta[:-1]) & (delta[1:] != 0)).sum())
        if arm in ("T", "J", "A+", "I+", *NEST):
            out["contribution"][arm] = [attribution(*args) for args in
                                        zip(pred[30:].T, baseline[30:].T, y[30:].T, strict=True)]
    offset = np.rint(np.median(y[:30] - baseline[:30], axis=0)).astype(int)
    out["hold"]["offset"] = chunk(np.maximum(0, baseline[30:] + offset), y[30:], baseline[30:])
    out["offset"] = offset
    # Contiguous non-overlapping chunks; descriptive, not independent replicates.
    out["sensitivity"] = [dict(n=len(part), **{arm: abs(grid[arm][::20][part]-y[part]).sum()
                          for arm in ("U", "J", "T", "G")}) for part in np.array_split(np.arange(30, 124), 6)]
    assert [out["all"][s]["pooled"]["ae"] for s in ("S", "U", "M")] == [337, 306, 309]
    assert out["review"]["S"]["OCCUPIED"] == 45 and out["review"]["S"]["near20"] == 39
    save(WORK / "field_scores.json", out, True)
    for arm, r in out["hold"].items():
        x = r["pooled"]
        print(arm, "AE", [p["ae"] for p in r["panels"]], x["ae"], "all3", r["triple"],
              "sign/exact/spurious", x["sign"], x["exact_change"], x["spurious"],
              "near", out["review"].get(arm, {}).get("near20"))


if __name__ == "__main__":
    run()
