"""Post-seal panel count, shift, historic positive-point and visible-car scoring."""
from collections import Counter, defaultdict
from io import BytesIO
from itertools import combinations
from zipfile import ZipFile
import sys

from localio import BASE, TEMP, PUBLIC, read, check, sha, restore, np
from causal import boxes, paired
import sequence
import early

ARMS = ("S", "D", "H", "M", "U")
SITE_SHA = "1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1"
LABEL_SHA = "3cf3ebe9c40762f69071110dffd8b63102fa7ba4254730af3ef66be45c45021d"


def references():
    sys.path.insert(0, str(BASE / "overlap_evidence"))
    from points import references as projected, evaluations, archive
    refs = projected()
    camera = {p: int(c)-1 for c, q in refs.items() for p in q["all"]}
    tests = defaultdict(list)
    for point, frame, pts, _, label, _, _ in evaluations(archive()):
        tests[str(frame)].append((point, pts, label))
    y = read(check(TEMP.parent / "field-counts-private.json", SITE_SHA))["truth"]
    return np.asarray(y, int), refs, camera, tests


def labels():
    code = "bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame"
    gt = {}
    with ZipFile(check(PUBLIC / "multiclass_ground_truth.zip", LABEL_SHA)) as z:
        for m in z.namelist():
            if m.startswith(code) and m.endswith(".txt"):
                f, c = m[len(code):-4].split("_cam")
                key = f"{int(c)}/{int(f)}"
                assert key not in gt
                gt[key] = np.loadtxt(BytesIO(z.read(m)), ndmin=2).reshape(-1, 4)
    return gt


def site_metrics(x, y, base):
    e, b = x-y, base-y
    delta, target = np.diff(x, axis=0), np.diff(y, axis=0)
    a = abs(delta-target)
    changed = target != 0
    return dict(n=x.size, abs_error=abs(e).sum(), mae=abs(e).mean(), exact=(e == 0).sum(),
                over=(e > 0).sum(), under=(e < 0).sum(), better=(abs(e) < abs(b)).sum(),
                worse=(abs(e) > abs(b)).sum(), delta_n=delta.size,
                delta_error=a.sum(), delta_mae=a.mean(), changed=changed.sum(),
                sign=(delta*target > 0).sum(), missed=(changed & (delta == 0)).sum(),
                reversed=(delta*target < 0).sum(), exact_change=(changed & (a == 0)).sum(),
                spurious=(~changed & (delta != 0)).sum(), unchanged=(~changed).sum(),
                changed_error=a[changed].sum(), unchanged_error=a[~changed].sum())


def site():
    y, refs, camera, tests = references()
    from points import assignments
    proximity, grid, stream = defaultdict(Counter), defaultdict(list), defaultdict(Counter)
    grids, lag, review = [], [], set()
    for row in sequence.results("site"):
        k = row["grid"]
        if k is not None:
            grids.append(k)
            lag.append(k/2-row["t"])
        if row["key"] in tests:
            review.add(row["key"])
        for s in ARMS:
            if k is not None:
                grid[s].append([len(x) for x in row[s]])
                stream[s].update(held=sum(row["held"]) if s in ("H", "M") else 0,
                                 dropped=sum(row["dropped"]) if s in ("D", "M") else 0,
                                 same_boxes=sum(x == y for x, y in zip(row["S"], row[s], strict=True)))
            for p, pts, label in tests.get(row["key"], []):
                assert pts == round(row["t"], 6)
                proximity[s][label] += 1
                if label != "OCCUPIED":
                    continue
                i = camera[p]
                raw = (boxes(row[s][i])[:, :4] / [864, 486, 864, 486]).tolist()
                for d in (12, 20, 30):
                    hits, _ = assignments(raw, refs[str(i+1)]["points"], "bottom"+str(d))
                    proximity[s]["near"+str(d)] += int(p in hits)
                    if d == 20 and p in hits:
                        proximity[s]["from_hold"] += int(s in ("M", "H") and
                            hits[p]["index"] >= len(row[s][i])-row["held"][i])
    assert set(tests) == review and len(review) == 42 and grids == list(range(2461))
    assert -1e-8 <= min(lag) <= max(lag) < .05
    baseline = np.asarray(grid["S"])
    out = {}
    for s in ARMS:
        a = np.asarray(grid[s])
        p, b = a[::20], baseline[::20]
        assert p.shape == y.shape == (124, 3)
        d = np.diff(a, axis=0)
        stream[s].update(panel_ticks=a.size, panel_steps=d.size, jumps=(d != 0).sum(),
                         one_tick_return=((d[1:] == -d[:-1]) & (d[1:] != 0)).sum(),
                         mean_step=abs(d).mean(), changed_vs_s=(a != baseline).sum())
        out[s] = dict(overall=site_metrics(p, y, b), exact_triple=(p == y).all(axis=1).sum(),
                      panels=[site_metrics(*args) for args in zip(p.T, y.T, b.T, strict=True)],
                      # Chunk counts, not a claim of independent blocks.
                      blocks=[site_metrics(p[i:i+31], y[i:i+31], b[i:i+31]) for i in range(0, 124, 31)],
                      stream=stream[s], proximity=proximity[s])
    a = out["S"]
    assert a["overall"]["abs_error"] == 337 and out["U"]["overall"]["abs_error"] == 306
    assert a["overall"]["sign"] == 18 and a["overall"]["exact_change"] == 10
    assert a["proximity"]["near20"] == 39 and a["proximity"]["OCCUPIED"] == 45
    return out


def public_total(c):
    return dict(c, fp=c["pred"]-c["tp"], fn=c["truth"]-c["tp"],
                f1=2*c["tp"]/(c["pred"]+c["truth"]) if c["pred"]+c["truth"] else None,
                mae=c["abs_error"]/c["n"])


def public(split, truth):
    scores = defaultdict(lambda: defaultdict(Counter))
    arms = ARMS if split == "late" else ARMS[:-1]
    unique = set()
    frames = defaultdict(lambda: defaultdict(dict))
    for row in sequence.results(split):
        key = row["key"]
        assert key not in unique
        unique.add(key)
        gt = truth.get(key, np.empty((0, 4)))
        for s in arms:
            observed = boxes(row[s][0])
            hits = int(paired(observed, gt, .50).sum())
            n, m = len(observed), len(gt)
            is_joint = hits == n == m
            frames[s][row["grid"]][row["scene"]] = (key in truth, bool(m), n == m, is_joint)
            if s == "S":
                baseline = is_joint
            item = dict(n=1, pred=n, truth=m, tp=hits, exact=int(n == m), abs_error=abs(n-m),
                        joint=int(is_joint), wrong_at_exact=int(n == m and hits != m),
                        gained=int(not baseline and is_joint), lost=int(baseline and not is_joint),
                        held=row["held"][0] if s in ("H", "M") else 0,
                        dropped=row["dropped"][0] if s in ("D", "M") else 0)
            for group in ("all", "files" if key in truth else "missing",
                          "view_"+str(int(row["scene"])+1)):
                scores[s][group].update(item)
    assert len(unique) == 726
    results = {}
    for s in arms:
        results[s] = {k: public_total(v) for k, v in sorted(scores[s].items())}
        triples = defaultdict(Counter)
        for panels in frames[s].values():
            assert len(panels) == 6
            for group in combinations(panels.values(), 3):
                files, positive, exact, joint = (all(column) for column in zip(*group))
                for k, keep in (("all", True), ("files", files), ("positive", positive)):
                    if keep:
                        triples[k].update(n=1, exact=int(exact), joint=int(joint))
        assert triples["all"]["n"] == 2420
        results[s]["triples"] = dict(triples)
    return results


def score():
    assert restore(sequence.SEAL, sequence.FILES.values(), sequence.config())
    field = site()
    gt = labels()
    ep = {z: public(z, gt) for z in ("early", "late")}
    assert ep["late"]["S"]["all"]["joint"] == 164 and ep["late"]["S"]["all"]["truth"] == 1874
    assert ep["late"]["S"]["files"]["n"] == 649
    baseline = field["S"]["overall"]
    gates = {}
    for k in ("M", "D", "H"):
        candidate = field[k]["overall"]
        checks = dict(mae=candidate["mae"] < baseline["mae"],
                      delta_mae=candidate["delta_mae"] < baseline["delta_mae"],
                      sign=candidate["sign"] >= baseline["sign"],
                      exact_change=candidate["exact_change"] >= baseline["exact_change"],
                      spurious=candidate["spurious"] <= baseline["spurious"],
                      near20=field[k]["proximity"]["near20"] >= field["S"]["proximity"]["near20"])
        for split, variants in ep.items():
            for metric in ("f1", "joint"):
                checks[split+"_"+metric] = variants[k]["all"][metric] >= variants["S"]["all"][metric]
        gates[k] = dict(checks=checks, passed=all(checks.values()))
    return dict(methods=field, transfer=ep, gates=gates, seals=dict(
                early=sha(early.SEAL), stream=sha(sequence.SEAL)),
                cost=read(sequence.SEAL)["cost"], detector={k: read(early.SEAL)[k]
                    for k in ("n", "versions", "timing_ms")}, unique_vehicles=None,
                ground_positions=None, facility_total=None)


if __name__ == "__main__":
    ans = score()
    for s, r in ans["methods"].items():
        print(s, {k: int(r["overall"][k]) for k in ("abs_error", "exact", "delta_error", "sign",
            "exact_change", "spurious")}, r["exact_triple"], dict(r["proximity"]))
        for split, cuts in ans["transfer"].items():
            if s in cuts:
                print(split, {k: cuts[s]["all"][k] for k in ("tp", "pred", "truth", "f1", "joint")})
    print(ans["gates"])
