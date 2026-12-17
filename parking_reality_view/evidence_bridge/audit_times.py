"""Scalar event, box and point recount. No imports from the primary scoring scripts."""
from collections import Counter, defaultdict
from math import comb, dist
from zipfile import ZipFile
from scipy.optimize import linear_sum_assignment
import json
import re
import sys

from localio import BASE, PUBLIC, TEMP, TEMP_SHA, read, sha, restore, check, np
import sequence
import early

PANEL = ("S", "D", "H", "M", "U")


def check_totals(tally, reference):
    for key, value in tally.items():
        assert reference[key] == value, (key, value, reference[key])


def events(prediction, gold):
    totals = Counter()
    last = None
    for p, y in zip(prediction, gold, strict=True):
        totals.update(n=1, abs_error=abs(p-y), under=int(p < y), over=int(p > y), exact=int(p == y))
        if last is not None:
            dp, dy = p-last[0], y-last[1]
            e = abs(dp-dy)
            totals.update(delta_n=1, delta_error=e, sign=int(dp*dy > 0), reversed=int(dp*dy < 0),
                          changed=int(dy != 0), missed=int(dp == 0 and dy != 0),
                          exact_change=int(dp == dy != 0), unchanged=int(dy == 0),
                          spurious=int(dy == 0 and dp != 0), changed_error=e if dy else 0,
                          unchanged_error=e if not dy else 0)
        last = p, y
    return totals


def near(p, points, boxes, d):
    cost = np.zeros((len(points), len(boxes)))
    for i, pt in enumerate(points.values()):
        for j, (x1, _, x2, y2, *_) in enumerate(boxes):
            gap = dist(pt, [(x1+x2)*240/864, y2*270/486])
            if gap <= d:
                cost[i, j] = 1.e4-gap
    row, col = linear_sum_assignment(cost, maximize=True)
    return any(list(points)[i] == p and cost[i, j] > 0 for i, j in zip(row, col))


def field(report, diagnostic):
    sys.path.insert(0, str(BASE / "overlap_evidence"))
    from points import archive, references, evaluations
    from history import source
    y = source(BASE.parent / "sample_ground_truth.csv", list(range(0, 1231, 10)))[0]
    labels = read(check(TEMP.parent / "field-counts-private.json",
                        "1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1"))["truth"]
    assert list(map(list, y)) == labels
    historical, refs = defaultdict(list), references()
    for p, f, pts, _, label, _, _ in evaluations(archive()):
        historical[str(f)].append((p, pts, label))
    rows, test, sample = defaultdict(list), defaultdict(Counter), []
    for res, base in zip(sequence.results("site"), sequence.rows("site"), strict=True):
        for k in ("key", "grid", "t", "S", "U"):
            assert res[k] == base[k]
        for i, (held, drop) in enumerate(zip(res["held"], res["dropped"])):
            raw, d, h, m = (res[name][i] for name in "SDHM")
            assert len(raw)-drop == len(d) and len(h)-len(raw) == held
            assert h[:len(raw)] == raw and m == d + h[len(raw):]
        if res["grid"] is not None:
            if res["grid"] % 20 == 0:
                sample.append(res["key"])
            for k in PANEL:
                rows[k].append([len(x) for x in res[k]])
        for p, pts, label in historical.get(res["key"], []):
            assert round(res["t"], 6) == pts
            for k in PANEL:
                test[k][label] += 1
                if label == "OCCUPIED":
                    cam = next(c for c, r in refs.items() if p in r["all"])
                    for radius in (12, 20, 30):
                        test[k]["near"+str(radius)] += int(near(
                            p, refs[cam]["points"], res[k][int(cam)-1], radius))
    counts = {}
    for k in PANEL:
        ref = report[k]
        counts[k] = rows[k][::20]
        assert len(rows[k]) == 2461 and len(counts[k]) == len(y)
        check_totals(test[k], ref["proximity"])
        assert sum(tuple(p) == gt for p, gt in zip(counts[k], y)) == ref["exact_triple"]
        all_views = Counter()
        for i in range(3):
            tally = events([p[i] for p in counts[k]], [g[i] for g in y])
            check_totals(tally, ref["panels"][i])
            all_views.update(tally)
        check_totals(all_views, ref["overall"])
        for block in range(4):
            section = slice(31*block, 31*(block+1))
            pieces = Counter()
            for i in range(3):
                pieces.update(events([p[i] for p in counts[k][section]], [g[i] for g in y[section]]))
            check_totals(pieces, ref["blocks"][block])
        jumps = sum(x != w for p, q in zip(rows[k], rows[k][1:]) for x, w in zip(p, q))
        assert jumps == ref["stream"]["jumps"]
    prior = read(check(TEMP / "seal.json", TEMP_SHA))["site"]
    for model in ("A", "I", "B_NMS"):
        path = check(TEMP / (model+"-site-private.jsonl"), prior[model]["outputs"])
        choices = {}
        with path.open(encoding="utf8") as f:
            for line in f:
                r = json.loads(line)
                choices[r["key"]] = {m: list(map(len, r[m])) for m in ("U", "W", "S")}
        for m in ("U", "W", "S"):
            key = m if model == "B_NMS" and m != "W" else model+"_"+m
            z = [choices[t][m] for t in sample]
            if key in counts:
                assert counts[key] == z
            counts[key] = z
    for target in diagnostic.values():
        names = target["arms"]
        all3 = single = 0
        for n, gt in enumerate(y):
            all3 += all(gt[c] in {counts[k][n][c] for k in names} for c in range(3))
            single += any(tuple(counts[k][n]) == gt for k in names)
        assert target["triple_panel_switch"] == all3 and target["triple_one_choice"] == single
        for c in range(3):
            dev = [[counts[k][i][c]-goal[c] for k in names] for i, goal in enumerate(y)]
            assert target["absolute_floor"][c] == sum(min(map(abs, d)) for d in dev)
            assert target["all_low"][c] == sum(max(d) < 0 for d in dev)
            assert target["all_high"][c] == sum(min(d) > 0 for d in dev)
            assert target["exact_possible"][c] == sum(0 in d for d in dev)
    return dict(panel_counts=5*372, transitions=5*369, point_checks=5*45*3, grids=5*7383,
                diagnostic_choices=12*372)


def overlap(a, b):
    w = max(0., min(a[2], b[2])-max(a[0], b[0]))
    h = max(0., min(a[3], b[3])-max(a[1], b[1]))
    area = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])
    return area > 0 and w*h*3 >= area


def cardinality(a, b):
    # Incremental augmenting paths; no shared IoU or assignment function.
    candidates = [[j for j, ref in enumerate(b) if overlap(item, ref)] for item in a]
    taken = {}

    def visit(i, blocked):
        for j in candidates[i]:
            if j not in blocked:
                blocked.add(j)
                if j not in taken or visit(taken[j], blocked):
                    taken[j] = i
                    return True
        return False

    for i in range(len(a)):
        visit(i, set())
    return len(taken)


def epfl(transfer):
    gt = {}
    z = check(PUBLIC / "multiclass_ground_truth.zip",
              "3cf3ebe9c40762f69071110dffd8b63102fa7ba4254730af3ef66be45c45021d")
    with ZipFile(z) as f:
        for p in f.namelist():
            match = re.search(r"/gt_files242_car/visible_frame/det_frame(\d+)_cam(\d+)\.txt$", p)
            if match:
                num, cam = map(int, match.groups())
                values = list(map(float, f.read(p).split()))
                assert len(values) % 4 == 0
                gt[str(cam)+"/"+str(num)] = [values[i:i+4] for i in range(0, len(values), 4)]
    assert len(gt) == 1169
    for split, ref in transfer.items():
        bins = defaultdict(Counter)
        eligible = defaultdict(Counter)
        for r, src in zip(sequence.results(split), sequence.rows(split), strict=True):
            assert r["S"] == src["S"] and r["key"] == src["key"]
            gold = gt.get(r["key"], [])
            for name in ref:
                obs = r[name][0]
                tp = cardinality(obs, gold)
                correct = len(obs) == len(gold)
                complete = correct and tp == len(obs)
                for scope in ("all", "files" if r["key"] in gt else "missing", "view_"+str(int(r["scene"])+1)):
                    bins[name, scope].update(n=1, tp=tp, pred=len(obs), truth=len(gold),
                                             exact=int(correct), joint=int(complete),
                                             abs_error=abs(len(obs)-len(gold)))
                for k, valid in (("all", True), ("files", r["key"] in gt), ("positive", bool(gold))):
                    if valid:
                        eligible[name, k, r["grid"]].update(n=1, exact=int(correct), joint=int(complete))
        for (name, key), counter in bins.items():
            check_totals(counter, ref[name][key])
        triples = defaultdict(Counter)
        for (name, scope, _), counts in eligible.items():
            triples[name, scope].update({k: comb(v, 3) for k, v in counts.items()})
        for (name, scope), counts in triples.items():
            assert counts == ref[name]["triples"][scope]
    return dict(panels=726*9, triples=2420*9, files=len(gt))


def verify_times(report, diagnostic):
    assert restore(sequence.SEAL, sequence.FILES.values(), sequence.config())
    assert report["seals"] == dict(early=sha(early.SEAL), stream=sha(sequence.SEAL))
    return dict(site=field(report["methods"], diagnostic), epfl=epfl(report["transfer"]))
