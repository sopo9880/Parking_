"""Post-primary probes. Build supplemental observations before scoring, never overwrite VR01."""
import json

from common import HERE, ROOT, STORE, WORK, TEMP, TEMP_SHA, read, save, sha, check, consume, inputs, restore, lock
from companion import arms, cover, NEST
from fusion import boxes, np, match
from predict import PARENTS
from places import load_inputs
from connections import snapshot, edges


def high(name):
    out = {}
    stream = read(check(TEMP / "seal.json", TEMP_SHA))
    for s in ("site", "epfl"):
        path = check(TEMP / f"{name}-{s}-private.jsonl", stream[s][name]["outputs"])
        with path.open("rb") as f:
            out[s] = {r["key"]: r["S"] for r in map(json.loads, f)}
    folder = STORE / ("scale" if name == "I" else "predictions")
    seal = read(check(folder / f"{name}-public-seal.json", PARENTS[name]))
    path = check(folder / f"{name}-public-private.jsonl", seal["outputs" if name == "I" else "predictions"])
    with path.open("rb") as f:
        for r in map(json.loads, f):
            if r["source"] in ("cnr", "ndis"):
                out.setdefault(r["source"], {})[r["key"]] = r["det"]
    consume(name)
    for r, predictions in zip(read(WORK / "heldback.json"), read(WORK / (name + ".json")), strict=True):
        out.setdefault(r["source"], {})[r["key"]] = [predictions]
    return out


def compare():
    old = [high(n) for n in ("A", "I")]
    new = [read(WORK / f"low_{n}.json") for n in ("B_NMS", "A", "I")]
    answer, n, differences = {}, 0, [0, 0]
    for origin in ("site", "epfl", "static", "pk"):
        movie = origin in ("site", "epfl")
        for row in read(WORK / f"{origin}.json"):
            source, key = row.get("source", origin), row["key"]
            if source == "site" and key not in new[0][source]:
                continue
            base = row["arms"]["U"] if movie else [row["arms"]["S"]]
            panel = []
            for u, a, i, ls, la, li in zip(base, *(r[source][key] for r in old+new), strict=True):
                b = list(map(boxes, (u, a, i, ls, la, li)))
                for k in range(2):
                    p, q = b[k+1], b[k+4]
                    differences[k] += int(not np.array_equal(p, q[q[:, 4] >= .25]))
                panel.append(arms(*b))
                n += 1
            answer.setdefault(source, {})[key] = {s: [r[s] for r in panel] for s in NEST}
    assert n == 3263 and len(answer["site"]) == 166
    return answer, n, differences


def k_graph():
    _, positions, _, robust = load_inputs()
    anchors = {int(v): np.asarray(x["centers"]) for v, x in positions["cameras"].items()}
    links = {k: edges(x["retained"]) for k, x in robust["models"].items()}
    extra = {}
    original = {}
    for row in read(WORK / "static.json"):
        if row["source"] != "cnr":
            continue
        v, day, minute = row["key"].split("/")
        c, key = int(v), (int(v), day, int(minute))
        candidates = boxes(row["arms"]["J"])[:, :4] / [1000, 750, 1000, 750]
        n = len(row["arms"]["S"])
        assert row["arms"]["J"][:n] == row["arms"]["S"]
        old, _ = match(anchors[c], candidates[:n])
        free = np.setdiff1d(range(len(anchors[c])), old)
        ids, _ = match(anchors[c][free], candidates[n:])
        original[key] = {(c, int(i)) for i in old}
        extra[key] = {(c, int(i)) for i in free[ids]}
    answer = []
    for row in read(WORK / "trio.json"):
        graph = links["-".join(map(str, row["cameras"]))]
        keys = [(c, row["day"], t) for c, t in zip(row["cameras"], row["minutes"], strict=True)]
        active = set().union(*[original[k] for k in keys])
        assert active == set(map(tuple, row["arms"]["S"]["active"]))
        new = set().union(*[extra[k] for k in keys])
        kept = cover(active, new, graph)
        keep = sorted((i, j) for i, j in graph if i in kept and j in kept)
        total = len(snapshot(kept, graph))
        assert kept >= active and total >= row["arms"]["S"]["graph"]["count"]
        answer.append(dict(active=sorted(kept), local=len(kept), graph=dict(edges=keep, count=total)))
    return answer


def run():
    names = ("vr", "pk", "low_B_NMS", "low_A", "low_I")
    for name in names:
        consume(name)
    config = dict(code=inputs(*(HERE / f for f in ("probe.py", "companion.py", "SUPPLEMENT_ko.md",
                                                   "fusion.py", "predict.py"))),
                  parents={k: sha(WORK / (k + ".seal.json")) for k in names})
    files = [WORK / "nested.json", WORK / "k_graph.json"]
    seal = WORK / "probe.seal.json"
    if restore(seal, files, config):
        print("Probes verified")
        return
    data, n, diff = compare()
    save(files[0], data)
    save(files[1], k_graph())
    lock(seal, files, config, frames=n, nonidentical_high=diff)
    print("Supplement frozen", n, "A/I changed boxes at 0.25", diff)


if __name__ == "__main__":
    run()
