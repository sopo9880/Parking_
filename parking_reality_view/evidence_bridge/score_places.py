"""CNRPark-EXT after fitting. The location IDs are never read by places.py."""
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean
import sys

from localio import BASE, read, restore, sha, encode
import places
import neighbours
from connections import METHODS as PRIMARY, edges

METHODS = PRIMARY + ("T", "TN")


def verified():
    assert restore(places.SEAL, [places.MODEL], places.config())
    assert restore(neighbours.SEAL, [neighbours.MODEL], neighbours.config())
    data = read(places.MODEL)
    extra = read(neighbours.MODEL)
    for name in ("models", "estimates"):
        for k in (data[name] if name == "models" else range(len(data[name]))):
            data[name][k].update(extra[name][k])
    data["reasons"] = extra["reasons"]
    original, positions, frames, robust = places.load_inputs()
    assert len(original) == 4073
    sys.path.insert(0, str(BASE / "clock_geometry"))
    from parking_refs import load, match
    patches, labels = load()
    pairs = {v: match(positions["cameras"][str(v)]["centers"], patches[v]) for v in places.VIEWS}
    mapping, strict = ({v: pair[j] for v, pair in pairs.items()} for j in (0, 1))
    return data, positions, frames, robust, patches, labels, mapping, strict


def describe(links, mapping):
    buckets = Counter(same=0, different=0, unknown=0)
    for (a, i), (b, j) in links:
        u, v = mapping[a].get(i), mapping[b].get(j)
        buckets["unknown" if u is None or v is None else "same" if u == v else "different"] += 1
    assert sum(buckets.values()) == len(links)
    return dict(n=len(links), **buckets)


def summary(rows):
    total = Counter()
    for z in rows:
        total.update(z)
    n = len(rows)
    return dict(n=n, **total, mae=total["abs_error"]/n, mapped_mae=total["mapped_error"]/n)


def compact(rows):
    stats = summary(rows)
    keep = ("n", "abs_error", "mae", "mapped_error", "mapped_mae", "exact_count", "exact_locations",
            "joint", "collapsed_different", "unverified_collapse", "remaining_duplicates", "correct_collapse")
    return {k: stats[k] for k in keep}


def score():
    data, positions, frames, robust, patches, labels, mapping, strict = verified()
    from decomposition import split
    days = positions["test_days"]
    graphs = {key: {method: edges(pairs) for method, pairs in family.items()}
              for key, family in data["models"].items()}
    assert len(graphs) == len(frames["models"]) == 84
    unions = {s: set.union(*(r[s] for r in graphs.values())) for s in METHODS}
    table, splits, seen, joint_support = defaultdict(list), defaultdict(list), set(), defaultdict(set)
    per_configuration = defaultdict(lambda: defaultdict(list))
    for r, counts, orig in zip(frames["table"], data["estimates"], robust["counts"], strict=True):
        cams = r["cameras"]
        key = "-".join(map(str, cams))
        keys = [(v, r["day"], t) for v, t in zip(cams, r["minutes"], strict=True)]
        assert r["day"] in days and 0 <= r["span"] == max(r["minutes"])-min(r["minutes"]) <= 5
        assert counts["R"] == orig["result"]["count"]
        if not all(k in labels for k in keys):
            continue
        refs = [labels[k] for k in keys]
        conflict = any(a[k] != b[k] for a, b in combinations(refs, 2) for k in a.keys() & b.keys())
        seen.update(keys)
        classes = ["all", "same_minute" if not r["span"] else "lag_1_5",
                   "conflict" if conflict else "consistent", "D" + str(days.index(r["day"])+1)]
        if not conflict and not r["span"]:
            classes.append("same_consistent")
        idx = len(table["R"])
        for name in classes:
            splits[name].append(idx)
        active = set(map(tuple, r["active"]))
        assert len(active) == r["local"]
        for method in METHODS:
            assert graphs[key]["R"] <= graphs[key][method]
            pairs = {(a, b) for a, b in graphs[key][method] if a in active and b in active}
            joint_support[method].update(pairs)
            row = dict(active=r["active"], local=r["local"], graph=dict(edges=pairs, count=counts[method]))
            out = split(row, refs, mapping, "graph")
            error = abs(out["total"]-out["truth"])
            out.update(abs_error=error, mapped_error=abs(out["known_count"]-out["truth"]),
                       exact_count=int(error == 0), joint=int(error == 0 and out["exact_locations"]),
                       lower_bound=int(r["local"] < out["truth"]), active=len(active))
            if method == "R":
                anchor = out
            out.update(better=int(error < anchor["abs_error"]), worse=int(error > anchor["abs_error"]),
                       mapped_better=int(out["mapped_error"] < anchor["mapped_error"]),
                       mapped_worse=int(out["mapped_error"] > anchor["mapped_error"]),
                       correct_but_more_error=int(out["correct_collapse"] > anchor["correct_collapse"]
                                                  and out["mapped_error"] > anchor["mapped_error"]))
            table[method].append(out)
            per_configuration[key][method].append(out)
    assert len(splits["all"]) == 4571 and len(per_configuration) == 81
    results = {}
    for s in METHODS:
        dg = [summary(seq[s]) for seq in per_configuration.values()]
        baseline = [summary(seq["R"]) for seq in per_configuration.values()]
        additional = unions[s] - unions["R"]
        results[s] = dict(all=summary(table[s]), links=describe(unions[s], mapping),
                          strict=describe(unions[s], strict), added=describe(additional, mapping),
                          added_strict=describe(additional, strict),
                          added_ever_simultaneous=describe(additional & joint_support[s], mapping),
                          strata={k: compact([table[s][i] for i in ix]) for k, ix in sorted(splits.items())
                                  if k != "all"},
                          configurations=dict(n=len(dg), macro_mae=mean(z["mae"] for z in dg),
                                              macro_mapped_mae=mean(z["mapped_mae"] for z in dg),
                                              **{q: sum(compare(v[f], b[f]) for v, b in zip(dg, baseline))
                                                 for q, f, compare in (
                                                     ("lower_error", "mae", float.__lt__),
                                                     ("higher_error", "mae", float.__gt__),
                                                     ("lower_mapped", "mapped_mae", float.__lt__),
                                                     ("higher_mapped", "mapped_mae", float.__gt__),
                                                     ("more_locations", "exact_locations", int.__gt__),
                                                     ("fewer_locations", "exact_locations", int.__lt__))}))
    r = results["R"]
    assert r["links"] == dict(n=175, same=123, different=0, unknown=52)
    gates = {}
    for candidate, negative in (("B", "N"), ("T", "TN")):
        b, n = results[candidate], results[negative]
        checks = dict(wrong_links=b["links"]["different"] <= r["links"]["different"],
                      wrong_merge=b["all"]["collapsed_different"] <= r["all"]["collapsed_different"],
                      extra_links=b["links"]["same"] > r["links"]["same"],
                      negative=b["added"]["same"] > n["added"]["same"],
                      location=b["all"]["exact_locations"] > r["all"]["exact_locations"],
                      count=b["all"]["mae"] < r["all"]["mae"])
        gates[candidate] = dict(checks=checks, passed=all(checks.values()))
    fit = list(data["pairs"].values())
    seal = read(places.SEAL)
    return dict(configurations=len(graphs), observed=len(per_configuration), bundles=len(frames["table"]),
                rated=len(table["R"]), distinct_images=len(seen), annotated_pairs=sum(
                    len(patches[c].keys() & patches[d].keys()) for c, d in combinations(places.VIEWS, 2)),
                patches=sum(map(len, patches.values())), mapped=sum(map(len, mapping.values())),
                strict=sum(map(len, strict.values())),
                anchors=sum(len(z["centers"]) for z in positions["cameras"].values()),
                fit_frames=2653, test_frames=1420, pairs=len(fit),
                paired_range_by_split=[[min(r["paired"][i] for r in fit), max(r["paired"][i] for r in fit)]
                                       for i in range(2)],
                proposed={m: sum(row["proposed"][m] for row in fit) for m in PRIMARY[1:]},
                fit_seconds=seal["training_s"], total_seconds=seal["elapsed_s"], seal=sha(places.SEAL),
                methods=results, gates=gates, guard_reasons=data["reasons"], guard_seal=sha(neighbours.SEAL))


if __name__ == "__main__":
    result = score()
    print(encode({k: (v["links"], v["added_strict"], v["all"], v["configurations"])
                  for k, v in result["methods"].items()}, True))
    print(result["gates"])
