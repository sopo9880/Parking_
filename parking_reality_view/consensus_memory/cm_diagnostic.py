"""Secondary analysis only. Do not replace or modify frozen CM01 predictions."""
from collections import Counter, defaultdict
import json

from vault import OUT, read, check, STORE, load, verify
from cm_field import RF_SHA, shifts, chunk, counts
from score_series import SITE_SHA
from cm_predict import unpack
from cm_public import annotations, assess, changes, collapse
from public_eval import filter_roi
from memory import boxes, parent_mask, match, np, iou

SEED = 20261217


def links(base, extra, witness):
    """Test a second box using only an unclaimed observation from another detector."""
    if not len(extra):
        return np.zeros(0, bool)
    l, r = match(base, witness)
    owners = []
    for q in extra:
        ok = [j for j in range(len(base)) if parent_mask(q[None], base[j:j+1])[0]]
        owners.append(max(ok, key=lambda j:iou(q[None], base[j:j+1])[0, 0]) if ok else -1)
    eligible = np.flatnonzero(np.isin(owners, l))
    rest = np.delete(witness, r, axis=0)
    good = np.zeros(len(extra), bool)
    a, b = match(extra[eligible], rest)
    good[eligible[a]] = True
    return good


def retained(p, r):
    d = boxes(unpack(p)["D"])
    q = boxes(p["H"])
    if not len(q):
        return d, q
    assert r is not None
    return d, q[links(d, q, boxes(r))]


def target_evidence(d, q, gt):
    """Exclusive categories: take existing D assignments first, not optimistic relabeling."""
    left, claimed = match(d, gt)
    rest = np.delete(gt, claimed, axis=0)
    extra, _ = match(q, rest)
    count = len(match(np.vstack((d, q)), gt)[0])-len(left)
    both = links(d, q, gt)
    sc = iou(q, gt) >= .50
    candidate = np.isin(np.arange(len(q)), extra)
    other = ~candidate & sc.any(axis=1)
    taken = other & sc[:, claimed].any(axis=1)
    assert 0 <= both.sum() <= candidate.sum() <= count <= len(q)
    return dict(total=len(q), additional=count, residual=int(candidate.sum()),
                both_supported=int(both.sum()), overlaps_claimed=int(taken.sum()),
                competed=int((other & ~taken).sum()), no_hit=int((~sc.any(axis=1)).sum()))


def field_extra():
    rows = load("cm_site")
    indices = [r for r in rows if r["grid"] is not None and r["grid"] % 20 == 0][30:]
    gt = np.asarray(read(check(STORE/"field-counts-private.json", SITE_SHA))["truth"], int)[30:]
    u, d, h = [np.asarray([counts(row, a) for row in indices]) for a in ("U", "D", "H")]
    assert u.shape == gt.shape == h.shape == d.shape == (94, 3) and (h >= d).all()
    m = read(check(STORE/"predictions/C960-site-seal.json", RF_SHA))
    rows_rf = check(STORE/"predictions/C960-site-private.jsonl", m["predictions"])
    rf = {a["key"]:a["det"] for a in map(json.loads, rows_rf.read_bytes().splitlines())}
    accepted = []
    total = 0
    for row in rows:
        if row["key"] not in rf:
            continue
        n = [len(retained(p, r)[1]) for p, r in zip(row["panels"], rf[row["key"]], strict=True)]
        total += sum(n)
        if row["grid"] is not None and row["grid"] >= 600 and row["grid"] % 20 == 0:
            accepted.append(n)
    control = d + np.asarray(accepted)
    return dict(roll_q_only=shifts(h, gt, d), roll_d_only=shifts(h, gt, u+h-d),
                witness_accepted=total, on_hold=sum(map(sum, accepted)), R=chunk(control, gt, u))


def paired(scenes):
    """Resample original photos within source, keeping 21 views and the arms paired."""
    generator = np.random.default_rng(SEED)
    indices = []
    for src in ("cnr", "ndis"):
        ids = [i for i, s in enumerate(scenes) if s[0] == src]
        indices.append(generator.choice(ids, size=(10000, len(ids)), replace=True))
    ix = np.column_stack(indices)
    records = {}
    for arm in ("D", "H", "R"):
        arr = np.asarray([[row[arm][k] for k in ("tp","pred","truth","ae","joint","n")]
                          for _, row in scenes], float)
        sums = arr[ix].sum(axis=1)
        tp, m, n, ae, joint, frames = sums.T
        records[arm] = dict(f1_pp=200*tp/(m+n), mae=ae/frames, joint_pp=100*joint/frames)
    def interval(changes):
        return np.percentile(changes, [2.5, 50, 97.5]).round(5)
    return {a:{k:interval(v-records["D"][k]) for k, v in values.items()}
            for a, values in records.items() if a != "D"}


def public_extra():
    samples = load("cm_noise")
    support = load("witness")
    data = annotations(samples)
    calls = total = accepted = 0
    by = defaultdict(lambda:defaultdict(Counter))
    evidence = defaultdict(lambda:defaultdict(Counter))
    reach = defaultdict(lambda:defaultdict(Counter))
    scenes = []
    for row, witness in zip(samples, support, strict=True):
        if row["group"] != "case":
            assert not any(p["H"] for p in row["steps"]) and all(q is None for q in witness)
            continue
        src, k = row["source"], (row["source"], row["key"])
        trial = defaultdict(Counter)
        series = defaultdict(list)
        for p, r in zip(row["steps"], witness, strict=True):
            assert (r is not None) == bool(p["H"])
            calls += int(r is not None)
            total += len(p["H"])
            d, extra = retained(p, r)
            accepted += len(extra)
            if k not in data:
                continue
            target, box = data[k]
            base = filter_roi(d, box)
            h = filter_roi(boxes(p["H"]), box)
            new = filter_roi(extra, box)
            preds = dict(U=filter_roi(boxes(p["U"]), box), D=base, H=np.vstack([base, h]), R=np.vstack([base, new]))
            for a, v in assess(preds, target).items():
                trial[a].update(v)
                series[a].append(v["pred"])
            for a, q in (("H", h), ("R", new)):
                e = target_evidence(base, q, target)
                for group in (src, "all"):
                    evidence[group][a].update(e)
        if k in data:
            for a, v in trial.items():
                v.update(scenes=1, steps=20, spurious=changes(series[a]))
                for group in (src, "all"):
                    by[group][a].update(v)
            for a in ("H", "R"):
                for group in (src, "all"):
                    reach[group][a].update(scenes=1, active=int(trial[a]["pred"] > trial["D"]["pred"]),
                                           gained_tp=int(trial[a]["tp"] > trial["D"]["tp"]),
                                           lost_joint=int(trial[a]["joint"] < trial["D"]["joint"]))
            scenes.append((src, trial))
    assert calls == verify("witness")["calls"] == 357 and len(scenes) == 26
    return dict(calls=calls, total=total, accepted=accepted, scores=collapse(by), supports=evidence, scene_reach=reach,
                bootstrap=dict(seed=SEED, n=10000, deltas=paired(scenes)))


def run():
    return dict(field=field_extra(), stress=public_extra())
