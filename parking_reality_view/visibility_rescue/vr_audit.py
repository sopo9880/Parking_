"""Independent arithmetic and matching checks on sealed local outputs, without model calls."""
import argparse
import csv
import hashlib
from collections import Counter, defaultdict

from common import ROOT, WORK, consume, read, save
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def cardinality(pred, gt, threshold):
    """Alternative to the weighted Hungarian solver: binary graph, sparse Hopcroft-Karp."""
    if not len(gt) or not len(pred):
        return 0
    p = pred[:, :4].T[:, :, None]
    q = gt[:, :4].T[:, None, :]
    union0 = (p[2]-p[0])*(p[3]-p[1]) + (q[2]-q[0])*(q[3]-q[1])
    cross = (np.minimum(p[2], q[2])-np.maximum(p[0], q[0])).clip(0)
    cross *= (np.minimum(p[3], q[3])-np.maximum(p[1], q[1])).clip(0)
    edges = csr_matrix(cross/(union0-cross) >= threshold)
    return int((maximum_bipartite_matching(edges, perm_type="column") >= 0).sum())


def public(which):
    from public_eval import cases
    expected = read(WORK / f"{which}_scores.json")
    counts = defaultdict(lambda: defaultdict(Counter))
    ids = set()
    checked = 0
    for camera, item, gt, views in cases(which):
        assert (camera, item) not in ids
        ids.add((camera, item))
        for arm, pred in views.items():
            n, m = len(pred), len(gt)
            a, b = [cardinality(pred, gt, t) for t in (.50, .75)]
            assert b <= a <= min(n, m)
            checked += 2
            counts[camera][arm].update(n=1, pred=n, truth=m, tp=a, tp75=b, ae=abs(n-m),
                                       exact=int(n == m), joint=int(n == m == a), joint75=int(n == m == b))
    for camera, arms in counts.items():
        for arm, fields in arms.items():
            target = expected[camera][arm]
            assert all(value == target[k] for k, value in fields.items()), (camera, arm)
    result = dict(images=len(ids), sparse_checks=checked, mismatches=0)
    if which == "pk":
        import pklot
        old = pklot.load()[0]
        held = read(WORK / "heldback.json")
        assert len(old) == 1152 and len(held) == 360
        for key in ("key", "filename", "sha", "pixel"):
            assert len({r[key] for r in held}) == 360
            assert not {r[key] for r in old}.intersection({r[key] for r in held})
        for name in pklot.PK_SOURCES:
            latest = max((r["day"] for r in old if r["source"] == name and r["split"] == "train"), default="")
            actual = [r for r in held if r["source"] == name]
            assert len(actual) == 120 and all(r["day"] > latest for r in actual)
            order = [hashlib.sha256(("VR01/" + name + "/" + r["key"]).encode()).digest() for r in actual]
            assert order == sorted(order)
        result.update(old=1152, new=360, shared_id_file_or_pixels=0)
    return result


def field():
    rows = read(WORK / "site.json")
    supplemental = read(WORK / "nested.json")["site"]
    metrics = read(WORK / "field_scores.json")
    truth = []
    with (ROOT.parent / "sample_ground_truth.csv").open(encoding="utf-8-sig") as f:
        for i, r in enumerate(csv.DictReader(f)):
            m, s = map(int, r["timestamp"].split(":"))
            assert 60*m+s == 10*i
            truth.append(tuple(int(r[f"cctv{v}_count"]) for v in (1, 2, 3)))
    samples = [r for r in rows if r["grid"] is not None and not r["grid"] % 20]
    assert len(samples) == len(truth) == 124
    checks, links, extra = 0, 0, 0
    for row in rows:
        for u, j, t in zip(*(row["arms"][arm] for arm in ("U", "J", "T")), strict=True):
            assert u == j[:len(u)] and j == t[:len(j)]
            links += 1
            extra += len(t)-len(u)
    for row in samples:
        row["arms"].update(supplemental[row["key"]])
    for part, ab in (("dev", (0, 30)), ("hold", (30, 124)), ("all", (0, 124))):
        for arm, total in metrics[part].items():
            counted = Counter()
            errors = [0, 0, 0]
            prev = None
            for i in range(*ab):
                base = "U" if arm == "offset" else arm
                p = [len(x) for x in samples[i]["arms"][base]]
                if arm == "offset":
                    p = [max(0, a+b) for a, b in zip(p, metrics["offset"])]
                y = truth[i]
                counted["triple"] += tuple(p) == y
                counted["exact_sum"] += sum(p) == sum(y)
                for view, (pred, target) in enumerate(zip(p, y, strict=True)):
                    errors[view] += abs(target-pred)
                    counted["exact"] += pred == target
                    counted["over"] += pred > target
                    counted["under"] += pred < target
                    if prev is not None:
                        a, b = pred-prev[view], target-truth[i-1][view]
                        counted["steps"] += 1
                        counted["changed"] += b != 0
                        counted["sign"] += a*b > 0
                        counted["exact_change"] += a == b != 0
                        counted["spurious"] += a != 0 and b == 0
                        counted["delta_ae"] += abs(a-b)
                        counted["missed"] += a == 0 and b != 0
                        counted["reversed"] += a*b < 0
                prev = p
            assert errors == [v["ae"] for v in total["panels"]] and sum(errors) == total["pooled"]["ae"]
            assert all(value == (total | total["pooled"])[k] for k, value in counted.items())
            checks += 1
    return dict(csv_rows=124, summary_rows=checks, preserved_panels=links, additions_over_u=extra,
                mismatches=0)


def graph():
    from groups import mapping
    pairs, labels = mapping()
    table = read(WORK / "trio.json")
    k_rows = read(WORK / "k_graph.json")
    refs = read(WORK / "graph_scores.json")
    counts = defaultdict(Counter)
    checks, ignored = 0, 0
    for row, k in zip(table, k_rows, strict=True):
        times = [(c, row["day"], m) for c, m in zip(row["cameras"], row["minutes"])]
        if any(t not in labels for t in times):
            ignored += 1
            continue
        actual = {i for key in times for i, on in labels[key].items() if on}
        for arm, report in (row["arms"] | {"K": k}).items():
            ids = set(map(tuple, report["active"]))
            parent = {i: i for i in ids}
            def find(i):
                while i != parent[i]:
                    i = parent[i]
                return i
            for a, b in report["graph"]["edges"]:
                parent[find(tuple(a))] = find(tuple(b))
            parts = defaultdict(list)
            for node in ids:
                parts[find(node)].append(node)
            assert len(parts) == report["graph"]["count"]
            missing = mixed = unknown = repeats = raw_unknown = 0
            all_tags = Counter()
            for cluster in parts.values():
                assert len({i for i, _ in cluster}) == len(cluster)
                tags = [pairs[i][j] for i, j in cluster if j in pairs[i]]
                n = len(set(tags))
                mixed += max(0, n - 1)
                unknown += int(not n)
                repeats += len(tags)-n
                raw_unknown += len(cluster)-len(tags)
                all_tags.update(set(tags))
            missing = len(actual - set(all_tags))
            added = len(set(all_tags) - actual)
            remaining = sum(v-1 for v in all_tags.values())
            loc = not (missing or added or remaining or mixed)
            signed = len(parts) - len(actual)
            counts[arm].update(n=1, ae=abs(signed), joint=int(not signed and loc),
                               exact_locations=int(loc), unknown_only=unknown, correct_collapse=repeats,
                               remaining_duplicates=remaining, collapsed_different=mixed,
                               missed_occupied=missing, seen_on_free=added,
                               unverified_collapse=raw_unknown-unknown)
            checks += 1
    assert ignored == 1 and checks == 4571*3
    for arm, group in counts.items():
        assert all(refs["all"][arm][k] == v for k, v in group.items())
    return dict(union_find_checks=checks, not_scored=ignored, mismatches=0)


def run(which):
    consume("vr")
    consume("probe")
    consume("pk")
    data = field() if which == "field" else graph() if which == "graph" else public(which)
    save(WORK / f"verify_{which}.json", data, True)
    print(which, data, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("subject", choices=("field", "graph", "static", "pk", "epfl"))
    run(parser.parse_args().subject)
