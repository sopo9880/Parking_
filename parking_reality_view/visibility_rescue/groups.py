"""CNR location labels may only enter here, after all graph decisions are frozen."""
from collections import Counter, defaultdict
import sys

from common import ROOT, WORK, STORE, read, save, consume, check
from places import load_inputs
import numpy as np

sys.path.insert(0, str(ROOT / "clock_geometry"))
from parking_refs import load, match
from decomposition import split


def mapping():
    _, positions, _, _ = load_inputs()
    patches, labels = load()
    pairs = {int(v): match(np.asarray(x["centers"]), patches[int(v)])[0]
             for v, x in positions["cameras"].items()}
    return pairs, labels


def run():
    consume("vr")
    table = read(WORK / "trio.json")
    mapper, labels = mapping()
    sums = defaultdict(lambda: defaultdict(Counter))
    distinct = set()
    # Older published comparator used the standard map, not EB01's conservative R.
    receipt = read(check(STORE / "observations-seal.json",
                   "e7cd8a84971d5e388293d297d30b927c3806a254c542b3dd351f5574120f9cec"))
    standard = read(check(STORE / "triple-inputs-private.json", receipt["triple"]))["B_NMS"]
    consume("probe")
    k_graph = read(WORK / "k_graph.json")
    changed = 0
    for row, previous, k in zip(table, standard, k_graph, strict=True):
        row["arms"]["K"] = k
        assert row["arms"]["S"]["active"] == previous["active"]
        changed += int(row["arms"]["S"]["graph"]["count"] != previous["graph"]["count"])
        row["arms"]["S_standard"] = previous
        keys = [(v, row["day"], t) for v, t in zip(row["cameras"], row["minutes"], strict=True)]
        if any(k not in labels for k in keys):
            continue
        distinct.update(keys)
        refs = [labels[k] for k in keys]
        for arm, observations in row["arms"].items():
            z = split(observations, refs, mapper, "graph")
            exact = z["total"] == z["truth"]
            z.update(n=1, ae=abs(z["total"] - z["truth"]), exact=int(exact),
                     mapped_ae=abs(z["known_count"] - z["truth"]),
                     joint=int(exact and z["exact_locations"]), local=observations["local"],
                     over=int(z["total"] > z["truth"]), under=int(z["total"] < z["truth"]))
            assert z["joint"] == int(z["exact_locations"] and not z["unknown_only"])
            for group in ("all", "same" if not row["span"] else "lag"):
                sums[group][arm].update(z)
    out = {}
    for group, arms in sums.items():
        out[group] = {}
        for arm, c in arms.items():
            c.update(mae=round(c["ae"]/c["n"], 6), mapped_mae=round(c["mapped_ae"]/c["n"], 6))
            if arm == "K":
                print(group, arm, {k: c[k] for k in ("n", "mae", "mapped_mae", "exact_locations",
                                                "joint", "unverified_collapse", "collapsed_different")})
            out[group][arm] = dict(c)
    out["graph_control"] = dict(compared=len(standard), active_mismatch=0, changes=changed)
    s = out["all"]["S_standard"]
    assert (s["n"], s["ae"], s["joint"], s["exact_locations"]) == (4571, 47564, 18, 901)
    out["independent_images_upper_bound"] = len(distinct)
    save(WORK / "graph_scores.json", out, True)


if __name__ == "__main__":
    run()
