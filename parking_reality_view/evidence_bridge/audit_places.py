"""Separate recount of graph memberships using vertex degrees, not the production splitter."""
from collections import Counter
from itertools import combinations
import math
import sys

from localio import BASE, read, restore, sha, np
from scipy.optimize import linear_sum_assignment
import places
import neighbours


def markers(locations, patches):
    # Eligibility and costs rebuilt one coordinate at a time, independently of match().
    basic, strict = {}, {}
    for v, data in locations["cameras"].items():
        c = int(v)
        points = data["centers"]
        ids = list(patches[c])
        cost = np.zeros((len(points), len(ids)))
        for i, (x1, y1, x2, y2) in enumerate(points):
            for j, p in enumerate(ids):
                x, y, w, h = patches[c][p]
                u, v_ = ((x1+x2)*.5-x)/w, ((y1+y2)*.5-y)/h
                if 0 <= u <= 1 and 0 <= v_ <= 1:
                    cost[i, j] = 1000 - math.hypot(u-.5, v_-.5)
        rows, cols = linear_sum_assignment(cost, maximize=True)
        for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
            if cost[i, j] > 0:
                basic[c, i] = ids[j]
                if np.count_nonzero(cost[i]) == np.count_nonzero(cost[:, j]) == 1:
                    strict[c, i] = ids[j]
    return basic, strict


def recount(active, links, mp, target):
    near = {node: {node} for node in active}
    used = set()
    for a, b in links:
        if a in near and b in near:
            near[a].add(b)
            near[b].add(a)
            used.add((a, b))
    # With three cameras, each accepted group is a clique of size 1, 2 or 3.
    six = sum(6//len(row) for row in near.values())
    assert six % 6 == 0
    count = six//6
    leaders = {node for node in active if node == min(near[node])}
    assert count == len(leaders)
    present, total_mapped, represented = set(), 0, 0
    missing_id = false_join = erased = 0
    for v in leaders:
        group = near[v]
        assert len({c for c, _ in group}) == len(group) and all(near[i] == group for i in group)
        points = [mp[i] for i in group if i in mp]
        names = set(points)
        present |= names
        total_mapped += len(points)
        represented += len(names)
        missing_id += not names
        false_join += max(len(names)-1, 0)
        erased += len(points)-len(names)
    location_ok = (present == target and represented == len(present) and false_join == 0)
    delta = count-len(target)
    return used, dict(total=count, truth=len(target), active=len(active), abs_error=abs(delta),
                      mapped_error=abs(delta-missing_id), missed_occupied=len(target-present),
                      seen_on_free=len(present-target), remaining_duplicates=represented-len(present),
                      unlocated_raw=len(active)-total_mapped, exact_count=int(not delta),
                      exact_locations=int(location_ok), joint=int(location_ok and not delta),
                      unknown_only=missing_id, known_count=count-missing_id,
                      wrong_at_exact=int(not location_ok and not delta),
                      unverified_collapse=len(active)-count-erased-false_join,
                      collapsed_different=false_join, correct_collapse=erased)


def links_check(links, mapping, expected):
    frequency = Counter()
    for a, b in links:
        if a not in mapping or b not in mapping:
            frequency["unknown"] += 1
        elif mapping[a] == mapping[b]:
            frequency["same"] += 1
        else:
            frequency["different"] += 1
    assert sum(frequency.values()) == expected["n"]
    for k in ("same", "different", "unknown"):
        assert frequency[k] == expected[k]


def verify_places(result):
    assert restore(places.SEAL, [places.MODEL], places.config())
    assert restore(neighbours.SEAL, [neighbours.MODEL], neighbours.config())
    assert result["seal"] == sha(places.SEAL) and result["guard_seal"] == sha(neighbours.SEAL)
    _, locations, table, original = places.load_inputs()
    a, b = read(places.MODEL), read(neighbours.MODEL)
    sys.path.insert(0, str(BASE / "clock_geometry"))
    from parking_refs import load
    patches, labels = load()
    basic, strict = markers(locations, patches)
    assert len(basic) == result["mapped"] and len(strict) == result["strict"]
    branches = result["methods"]
    stats = {k: Counter() for k in branches}
    joint = {k: set() for k in branches}
    combined = {k: set() for k in branches}
    links = {}
    for key in a["models"]:
        groups = a["models"][key] | b["models"][key]
        links[key] = {k: {(tuple(x), tuple(y)) for x, y in raw} for k, raw in groups.items()}
        by = links[key]
        assert by["R"] <= by["T"] <= by["B"] and by["R"] <= by["TN"] <= by["N"]
        assert all(len(by[k]) == len(groups[k]) for k in groups)
        for s in branches:
            combined[s].update(by[s])
    n = missing = 0
    for i, frame in enumerate(table["table"]):
        raw = list(map(tuple, frame["active"]))
        key = "-".join(str(c) for c in frame["cameras"])
        assert len(raw) == len(set(raw))
        values = a["estimates"][i] | b["estimates"][i]
        assert values["R"] == original["counts"][i]["result"]["count"]
        truth = [labels.get((v, frame["day"], t)) for v, t in zip(frame["cameras"], frame["minutes"])]
        rated = all(x is not None for x in truth)
        target = {p for t in truth if t for p, bit in t.items() if bit}
        for name in branches:
            used, metrics = recount(raw, links[key][name], basic, target)
            assert metrics["total"] == values[name]
            if rated:
                stats[name].update(metrics)
                joint[name].update(used)
        n += rated
        missing += not rated
    assert n == 4571 and missing == 1
    for name, expected in branches.items():
        for key, value in stats[name].items():
            assert expected["all"][key] == value, (name, key, value)
        all_pairs = combined[name]
        added = all_pairs-combined["R"]
        for key, sub, mapping in (("links", all_pairs, basic), ("strict", all_pairs, strict),
                                  ("added", added, basic), ("added_strict", added, strict),
                                  ("added_ever_simultaneous", added & joint[name], basic)):
            links_check(sub, mapping, expected[key])
    return dict(frames=n+missing, graphs=len(links), branches=len(branches),
                predicted_counts=(n+missing)*len(branches), scored_counts=n*len(branches),
                terms_per_branch=len(stats["R"]), link_tables=5*len(branches))
