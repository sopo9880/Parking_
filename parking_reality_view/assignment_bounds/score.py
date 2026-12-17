"""AB01 separate scoring process. Vehicle ID columns are opened only after frozen()."""
from ab_store import (DLP, HOME, OLD, WORK, code, frozen, load, pinned, put, sha, source)
from collections import Counter
from io import BytesIO
from itertools import combinations
import json
import zipfile

import numpy as np
from constraints import METHODS, pair_set

SEAL = "dca7bb89ee6f011b032ce0e1b0912f91d668c5f47f774bcd8e42c4253e36d220"
TARGETS = "59f0551bc09a2a05fdd9116efa5d5fead49a5749a5f72cc7edb394060fa35667"
BASELINES = {"triplets.json": "526dfe0f1af05d8fcf1e17725c20051503aafd54ee60d22be7e55a7aa6efe654",
             "road.json": "a321687e908b108352de3c11cc1254d95cb9e6307bd29de06063bee435501f0d"}
SITE_PIN = "9089791ca4ae67b46ab570c4cbab4e318c99e5075500f1f46e5b12eac6a47113"


def checked_data():
    pinned(WORK/"predictions.json", SEAL)
    return frozen()


def ordered(data, stamps, width, height, ties, view):
    """Independent grouping by requested frame, ordering by geometry alone."""
    result = []
    selected = data[np.isin(data[:, 0], stamps) & (data[:, 4] > 0) & (data[:, 5] > 0)]
    for frame in stamps:
        rows = [(float((a+.5*w)/width), float((b+h)/height), int(key))
                for _, key, a, b, w, h in selected[selected[:, 0] == frame]]
        rows.sort(key=lambda q: q[:2])
        for i in range(1, len(rows)):
            if rows[i-1][:2] == rows[i][:2]:
                ties.append((view, len(result), i-1, i))
        result.append([k for _, _, k in rows])
    return result


def targets():
    with zipfile.ZipFile(source("synth")) as f:
        names = sorted(n for n in f.namelist() if n.endswith("/gt/gt.txt"))
        for scene in sorted({s.split("/")[0] for s in names}):
            ties = []
            views = [ordered(np.loadtxt(BytesIO(f.read(n)), delimiter=",", usecols=range(6), ndmin=2),
                             range(991, 1801, 5), 1920, 1080, ties, i)
                     for i, n in enumerate(n for n in names if n.startswith(scene+"/"))]
            town, family, _ = scene.split("-")
            yield scene, family, town, list(zip(*views, strict=True)), None, ties
    raw = np.loadtxt(source("road"), usecols=range(7))
    ties = []
    views = [ordered(raw[raw[:, 0] == c][:, [2,1,3,4,5,6]],
                     [1+(k*15+1)//2 for k in range(660, 1200)], 3840, 2160, ties, c-1) for c in range(1, 5)]
    yield "RoundaboutHD", "road", "road", list(zip(*views, strict=True)), None, ties
    private = load(pinned(DLP/"targets-private.json.gz", TARGETS))
    for k, v in private.items():
        if not v["dynamic"]:
            continue
        t = v["frames"][1:]
        assert [row["time"] for row in t] == list(range(30, 30+len(t)))
        yield "projection"+k, v["mode"], "clip"+str(v["clip"]), [r["ids"] for r in t], [
            r["count"] for r in t], []


def truths(labels, tri):
    carriers = {}
    for c in tri:
        for j, vehicle in enumerate(labels[c]):
            carriers.setdefault(vehicle, []).append((c, j))
    return len(carriers), {u+v for points in carriers.values()
                           for u, v in combinations(points, 2) if u[0] != v[0]}


def measurement(labels, tri, pred, marks, all_count=None):
    true, pairs = truths(labels, tri)
    tags = "".join(marks[c] for c in tri)
    conflict = sum({marks[a][i], marks[b][j]} == {"S", "M"} for a, i, b, j in pairs)
    scores = Counter(n=1, truth=true, raw=len(tags), pairs=len(pairs), no_shared=not pairs,
                     stationary=tags.count("S"), moving=tags.count("M"), unknown=tags.count("?"),
                     opposite=conflict, opposite_rows=conflict > 0)
    bad_lock = False
    if all_count is not None:
        scores.update(all_cars=all_count, hidden=all_count-true, incomplete=true != all_count)
    if "counts" in pred:
        for m in METHODS:
            groups = pred["groups"][m]
            found = pair_set([[tuple(x) for x in g] for g in groups])
            err = pred["counts"][m]-true
            wrong = found-pairs
            joint = found == pairs and err == 0
            c = dict(links=len(found), correct=len(found & pairs), wrong=len(wrong), missed=len(pairs-found),
                     abs=abs(err), high=err>0, low=err<0, exact=err==0, joint=joint,
                     wrong_rows=bool(wrong), deceptive=bool(wrong) and err==0,
                     no_overlap_wrong=bool(wrong) and not pairs)
            scores.update({m+"_"+k: int(v) for k, v in c.items()})
            if m == "D":
                base, loss, before = found, abs(err), joint
            elif m == "P":
                assert base <= found
                new = found - base
                bad_lock = bool(wrong)
                scores.update(new_correct=len(new & pairs), new_wrong=len(new - pairs),
                              better=abs(err)<loss, worse=abs(err)>loss,
                              joint_gain=joint and not before, joint_loss=before and not joint)
    for key in ("raw", "W", "lock", "Q"):
        if key not in pred:
            continue
        illegal = (key in ("Q", "W") and conflict > 0) or (key in ("lock", "Q") and bad_lock)
        bounds = pred[key]
        inside = bounds is not None and bounds[0] <= true <= bounds[1]
        assert illegal or inside
        m = dict(infeasible=bounds is None, outside=not inside, invalid=illegal,
                 false_safety=inside and illegal, valid=not illegal)
        if bounds is not None:
            a, b = bounds
            raw_width = pred["raw"][1]-pred["raw"][0]
            assert pred["raw"][0] <= a <= b <= pred["raw"][1]
            m.update(feasible=1, lo=a, hi=b, width=b-a, raw_paired=raw_width,
                     smaller=b-a<raw_width, single=b==a, single_bad=b==a and illegal,
                     below=true<a, above=true>b, productive=b-a<raw_width and not illegal)
            if all_count is not None:
                m.update(miss_all=not a <= all_count <= b)
        scores.update({key+"_"+k: int(v) for k, v in m.items()})
    return scores


def time_control(row, labels, t):
    result = Counter()
    for name, variant, lag in [("current","V",0), ("delayed","shifted",10)]:
        links = row["calls"][variant]
        hit = sum(labels[t][a][i] == labels[t-lag][b][j] for a, i, b, j in links)
        possible = sum(len(set(labels[t][c]) & set(labels[t-lag][d]))
                       for c, d in combinations(range(len(labels[t])), 2))
        result.update({name+"_links": len(links), name+"_correct": hit, name+"_eligible": possible,
                       name+"_wrong": len(links)-hit, name+"_samples": 1})
    return result


def cuts(ledger, name, scores):
    ledger.setdefault(name, Counter()).update(scores)


def baseline(primary, allroad):
    old = {k: load(pinned(OLD/k, sig, True)) for k, sig in BASELINES.items()}
    for name, data, ref in (("O", primary["O"], old["triplets.json"]["sets"]["O"]),
                            ("N", primary["N"], old["triplets.json"]["sets"]["N"]),
                            ("road", primary["road"], old["road.json"]["sensitivity"]),
                            ("road_raw", allroad, old["road.json"]["sets"])):
        for method in "ACD":
            comparison = {"n":"n", "raw_boxes":"raw", "true_union":"truth",
                          "actual_pairs":"pairs", "wrong":"wrong", "correct":"correct",
                          "absolute":"abs", "exact":"exact", "all_right":"joint", "kept":"links"}
            for before, now in comparison.items():
                k = now if now in ("n","raw","truth","pairs") else method+"_"+now
                if data[k] != ref[method]["observations"][before]:
                    raise ValueError((name, method, k, data[k], ref[method]["observations"][before]))


def site():
    # Observe only form availability and previous clock status, not the submitted entries.
    snapshot = load(pinned(HOME/"ParkingCrossViewEvidence20261217/site-final.json", SITE_PIN))
    cert = sum(row["decision"]["candidate"] for row in snapshot["field"].values())
    assert cert == 0 and len(snapshot["field"]) == 3
    index = HOME/"ParkingOcclusionProbe20261217/review/private-sample.json"
    folder = HOME/"ParkingPersistenceAudit20261217/blind"/sha(index)
    forms = [sum((folder/k/f"{s:02d}-{p}.json").is_file() for s in range(1, 25) for p in (1,2,3))
             for k in ("first","second")]
    private = load(WORK/"site.json.gz")
    assert private["world_positions"] is None and private["unique_count"] is None
    out = Counter()
    for i, row in enumerate(private["rows"]):
        marks = row["marks"]
        points = [s[i] for s in private["per_view_bottom_xy_over_width"]]
        assert [len(s) for s in marks] == [len(s) for s in points]
        p, = row["predictions"]
        s = "".join(marks)
        a, b = p["raw"]
        lower, upper = p["W"]
        assert upper == b == len(s)
        out.update(n=1, lo=a, hi=b, lower=lower, narrower=lower>a, width=b-lower, raw_width=b-a,
                   moving=s.count("M"), stationary=s.count("S"), unknown=s.count("?"))
        for j, m in enumerate(marks):
            out.update({f"panel{j+1}": len(m)})
    return dict(out, forms=forms, eligible=cert, facility=None, physical_positions=None)


def gates(total, by, lag):
    o = total["O"]
    areas = sum(v["new_correct"] > 0 for k, v in by.items() if k.startswith("O/"))
    tests = dict(more_correct=o["P_correct"]>o["D_correct"], lower_error=o["P_abs"]<o["D_abs"],
                 replicated=areas>=2, beat_delay=lag["O"]["current_correct"]>lag["O"]["delayed_correct"],
                 no_new_wrong=all(total[k]["new_wrong"]==0 for k in ("O","N","road")),
                 no_fewer_joint=all(total[k]["P_joint"]>=total[k]["D_joint"] for k in ("O","N","road")))
    verdicts = {"P": dict(pass_all=all(tests.values()), checks=tests)}
    for m in ("W", "Q"):
        checked = [v for v in total.values() if m+"_invalid" in v]
        checks = dict(narrower=o[m+"_width"]<o[m+"_raw_paired"],
                      compatible=all(v[m+"_invalid"]==0 for v in checked),
                      feasible=all(v[m+"_infeasible"]==0 for v in checked))
        verdicts[m] = dict(pass_all=all(checks.values()), checks=checks)
    return verdicts


def verify_ties(record, ties):
    """Source order cannot affect correctness if both points are unlinked wildcards."""
    for c, t, i, j in ties:
        row = record["rows"][t]
        assert row["marks"][c][i] == row["marks"][c][j] == "?"
        for key, edges in row["calls"].items():
            for a, u, b, v in edges:
                assert not (a == c and u in (i, j))
                if key != "shifted":
                    assert not (b == c and v in (i, j))
        if t + 10 < len(record["rows"]):
            assert not any(b == c and v in (i, j)
                           for _, _, b, v in record["rows"][t+10]["calls"]["shifted"])


def reference_only(labels, tri, prediction):
    """Emulate prior report literally on the three repeated-ID road timestamps."""
    sets = [set(labels[c]) for c in tri]
    raw, total = sum(map(len, sets)), len(set.union(*sets))
    actual = sum(len(i & j) for i, j in combinations(sets, 2))
    values = Counter(n=1, raw=raw, truth=total, pairs=actual)
    for m in "ACD":
        groups = prediction["groups"][m]
        links = pair_set([[tuple(x) for x in g] for g in groups])
        wrong = sum(labels[a][i] != labels[b][j] for a,i,b,j in links)
        err = raw - total - sum(len(g)-1 for g in groups)
        d = dict(abs=abs(err), links=len(links), wrong=wrong, correct=len(links)-wrong,
                 exact=err==0, joint=err==0 and wrong==0 and len(links)==actual)
        values.update({m+"_"+k: int(v) for k,v in d.items()})
    return values


def evaluate():
    checked_data()
    primary, strata, block, lag = {}, {}, {}, {}
    road_all = Counter()
    good = 0
    coordinate_ties = 0
    for scene, typ, location, targets_, count, ties in targets():
        record = load(WORK/(scene+".json.gz"))
        verify_ties(record, ties)
        coordinate_ties += len(ties)
        keep = [all(len(set(ids)) == len(ids) for ids in labels) for labels in targets_]
        if typ != "road":
            assert all(keep)
        for t, (frame, labels) in enumerate(zip(record["rows"], targets_, strict=True)):
            assert list(map(len, frame["marks"])) == list(map(len, labels))
            for tri, pred in zip(record["triples"], frame["predictions"], strict=True):
                if typ == "road":
                    road_all.update(reference_only(labels, tri, pred))
                if keep[t]:
                    value = measurement(labels, tri, pred, frame["marks"], None if count is None else count[t])
                    good += 1
                    cuts(primary, typ, value)
                    cuts(strata, typ+"/"+location, value)
                    cuts(block, scene, value)
            if t >= 12 and frame["calls"] is not None and keep[t] and keep[t-10]:
                cuts(lag, typ, time_control(frame, targets_, t))
        print("checked", scene, good, flush=True)
    baseline(primary, road_all)
    assert good == 11664+68040+2148+3656 and road_all["n"] == 2160
    metrics = dict(primary=primary, strata=strata, control=lag, site=site(), gates=gates(primary,strata,lag),
                   road_all=road_all, coordinate_ties=coordinate_ties)
    digest = put("scores.json", dict(metrics=metrics, blocks=block, decisions=SEAL, code=code(["score.py"])))
    print("Scored", digest)
    for name, series in primary.items():
        print(name, {k:series[k] for k in ["n","pairs","D_correct","P_correct","new_wrong","W_smaller",
                                          "W_invalid","Q_invalid","W_outside","Q_infeasible"]})
    print(json.dumps(metrics["gates"]), metrics["site"])


if __name__ == "__main__":
    evaluate()
