"""Construct candidate sets on sealed detector streams before consulting scores."""
from contextlib import ExitStack
import json
from time import perf_counter

from common import HERE, ROOT, STORE, TEMP, TEMP_SHA, WORK, check, read, save, restore, lock, inputs
from fusion import np, ARMS, ThreeCameras, View, static, match
from localio import CNR
from places import load_inputs
from connections import snapshot, edges

PARENTS = {"public": "b263fec456b17f1450b4a214d0e9a0f564229e9ea434685f7b66d56405c6c83b",
           "B_NMS": "e57ffb12081757983515a43bd72296f62a2053a0a153e926742af3b05f9e19a8",
           "A": "58b85582cbad25318fb25fd54bb5906440dfa3e3115b2563480856321f426dd1",
           "I": "5fb62c7ae9bbdceaf1691b0a89c09d96cc14bcc9f3cc915377557a4c276ead85"}


def aligned(paths):
    with ExitStack() as stack:
        streams = [stack.enter_context(p.open("rb")) for p in paths]
        for batch in zip(*streams, strict=True):
            yield tuple(map(json.loads, batch))


def streams(series):
    conf = read(check(TEMP / "seal.json", TEMP_SHA))[series]
    assert len({conf[n]["inputs"] for n in ("B_NMS", "A", "I")}) == 1
    src = [check(TEMP / f"{n}-{series}-private.jsonl", conf[n]["outputs"])
           for n in ("B_NMS", "A", "I")]
    scene, past, grids, rows, costs = None, [], [], [], []
    field = series == "site"
    keys = set()
    for b, a, i in aligned(src):
        meta = {k: b[k] for k in ("key", "t", "grid", "scene", "past")}
        assert all(meta[k] == a[k] == i[k] for k in meta)
        assert b["key"] not in keys
        keys.add(b["key"])
        g, t = b["grid"], b["t"]
        if b["scene"] != scene:
            scene, past = b["scene"], []
            view = ThreeCameras() if field else View()
        assert past == b["past"]
        obs = list(zip(b["S"], b["U"], a["S"], i["S"], strict=True))
        start = perf_counter()
        if field:
            panels = view.push(t, obs, record=g is not None)["panels"]
            assert g is None or abs(t - g/2) < .05
        else:
            assert len(obs) == 1 and g == t == int(b["key"].split("/")[1])
            panels = [view.push(t, *obs[0])]
        costs.append((perf_counter() - start) * 1000)
        if g is not None:
            past = (past + [t])[-2:]
            grids.append((scene, g))
        rows.append(dict(**meta, arms={k: [p[k] for p in panels] for k in ARMS}))
    if field:
        assert grids == [("triple", k) for k in range(2461)] and len(rows) == 2484
    else:
        assert len(rows) == 726 and set(grids) == {(str(c), t) for c in range(6) for t in range(122, 243)}
    return rows, dict(n=len(rows), p50_p95_ms=np.percentile(costs, [50, 95]).round(3))


def stills():
    meta = read(check(STORE / "public-seal.json", PARENTS["public"]))
    manifest = read(check(STORE / "public-private.json", meta["manifest"]))
    paths = []
    for n in ("B_NMS", "A", "I"):
        path = STORE / ("scale" if n == "I" else "predictions")
        seal = read(check(path / f"{n}-public-seal.json", PARENTS[n]))
        paths.append(check(path / f"{n}-public-private.jsonl",
                           seal["outputs" if n == "I" else "predictions"]))
    rows = []
    for m, obs in zip(manifest, aligned(paths), strict=True):
        assert all(m[k] == r[k] for r in obs for k in ("source", "key"))
        if m["source"] not in {"cnr", "ndis"}:
            continue
        assert all(len(r["det"]) == 1 for r in obs)
        if m["source"] == "cnr":
            assert m["size"] == [1000, 750]
        rows.append(dict(source=m["source"], key=m["key"], arms=static(*(r["det"][0] for r in obs))))
    assert len(rows) == 1679
    return rows


def trio(rows):
    _, positions, frames, robust = load_inputs()
    anchors = {int(v): np.asarray(x["centers"]) for v, x in positions["cameras"].items()}
    graphs = {k: edges(m["retained"]) for k, m in robust["models"].items()}
    active = {}
    for r in rows:
        if r["source"] != "cnr":
            continue
        cam, day, minute = r["key"].split("/")
        c = int(cam)
        for arm in ("S", "J"):
            boxes = r["arms"][arm][:, :4] / [1000, 750, 1000, 750]
            ids, _ = match(anchors[c], boxes)
            active[arm, c, day, int(minute)] = [(c, int(i)) for i in ids]
    assert len(active) == 2 * 1420
    out = []
    for row in frames["table"]:
        vs, ts = row["cameras"], row["minutes"]
        assert len(vs) == len(set(vs)) == len(ts) == 3 and max(ts)-min(ts) == row["span"] <= 5
        links = graphs["-".join(map(str, vs))]
        arms = {}
        for arm in ("S", "J"):
            nodes = {z for v, t in zip(vs, ts) for z in active[arm, v, row["day"], t]}
            keep = sorted((i, j) for i, j in links if i in nodes and j in nodes)
            arms[arm] = dict(active=sorted(nodes), local=len(nodes),
                             graph=dict(edges=keep, count=len(snapshot(nodes, links))))
        out.append(dict(cameras=vs, minutes=ts, day=row["day"], span=row["span"], arms=arms))
    assert len(out) == 4572
    return out


def run():
    code = inputs(HERE / "predict.py", HERE / "fusion.py", *(ROOT / "evidence_bridge" / f
                  for f in ("causal.py", "places.py", "connections.py")))
    config = dict(code=code, source=dict(temporal=TEMP_SHA, public=PARENTS, geometry=CNR))
    seal = WORK / "vr.seal.json"
    files = [WORK / f"{s}.json" for s in ("site", "epfl", "static", "trio")]
    if restore(seal, files, config):
        print("Verified; no recomputation")
        return
    stat = {}
    for name, dest in zip(("site", "epfl"), files[:2], strict=True):
        rows, stat[name] = streams(name)
        save(dest, rows)
        print("Saved", name, len(rows), flush=True)
        del rows
    rows = stills()
    save(files[2], rows)
    print("Saved static", len(rows), flush=True)
    save(files[3], trio(rows))
    lock(seal, files, config, runtime=stat)
    print("All frozen", stat, flush=True)


if __name__ == "__main__":
    run()
