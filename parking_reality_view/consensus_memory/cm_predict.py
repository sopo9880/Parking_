"""Commit predictions before touching any target values. All artifacts stay local."""
from time import perf_counter

from vault import (OUT, PRIOR, TEMP, TEMP_SHA, MODELS, read, check, parents, code,
                   sha, dump, ready, load, verify)
from memory import ARMS, Panel, np
from predict import aligned


def pack(panel, t, raw, record=True):
    arms, flags = panel.push(t, *raw, record=record)
    u, d = arms["U"], arms["D"]
    # Common prefixes are stored only once; the sealed record is enough to replay every arm.
    return dict(U=u, D=None if np.array_equal(u, d) else d,
                N=arms["N"][len(u):], Q=arms["Q"][len(u):],
                H=arms["H"][len(d):], flags=flags)


def unpack(data):
    u = data["U"]
    d = u if data["D"] is None else data["D"]
    q, k = data["Q"], sum(data["flags"]["q"][:2])
    assert len(q) == sum(data["flags"]["q"]) and len(data["H"]) == sum(data["flags"]["h"])
    assert len(d) == len(u) + data["flags"]["fill"] - data["flags"]["drop"]
    assert data["flags"]["raw"] == len(data["N"])
    return dict(U=u, N=u+data["N"], Q=u+q, F=u+q[:k], D=d, H=d+data["H"])


def args():
    return code("memory.py", "cm_predict.py")


def series(subject):
    folder = "cm_"+subject
    base = read(check(TEMP/"seal.json", TEMP_SHA))[subject]
    assert len({base[n]["inputs"] for n in MODELS}) == 1
    src = [check(TEMP/f"{n}-{subject}-private.jsonl", base[n]["outputs"]) for n in MODELS]
    cfg = dict(code=args(), series=subject, stream=TEMP_SHA, pins=parents("vr", "probe"))
    if ready(folder, cfg):
        print("Verified:", folder)
        return
    site = subject == "site"
    rows, times, grids, scene = [], [], [], None
    reset = [Panel() for _ in range(3)]
    for b, a, i in aligned(src):
        meta = {k:b[k] for k in ("key", "scene", "grid", "t", "past")}
        assert all(meta[k] == a[k] == i[k] for k in meta)
        if meta["scene"] != scene:
            scene, history = meta["scene"], []
            states = [Panel() for _ in range(3 if site else 1)]
        g, t = meta["grid"], meta["t"]
        assert history == meta["past"]
        tick = g if g is not None else t*2
        if g is not None:
            grids.append((scene, g))
            history = (history+[t])[-2:]
            assert abs(t-g/2) < .05 if site else t == g
        else:
            assert site and len(grids)-1 < tick < len(grids)
        triple = list(zip(b["U"], a["S"], i["S"], strict=True))
        start = perf_counter()
        panels = [pack(p, tick, obs, g is not None) for p, obs in zip(states, triple, strict=True)]
        if g is not None:
            times.append((perf_counter()-start)*1000)
        cold = []
        if site and g is not None and g >= 600:
            cold = [len(p.push(g, *o)[0]["H"]) for p, o in zip(reset, triple, strict=True)]
        rows.append(dict(**meta, panels=panels, cold=cold))
    assert len({r["key"] for r in rows}) == len(rows)
    if site:
        assert grids == [("triple", k) for k in range(2461)] and len(rows) == 2484
    else:
        assert len(rows) == 726 and set(grids) == {(str(c), g) for c in range(6) for g in range(122, 243)}
    dump(folder, cfg, rows, frames=len(rows), p50_p95_ms=np.percentile(times, [50, 95]).round(3))
    print(folder, len(rows), "sealed and verified", verify(folder)["p50_p95_ms"], flush=True)


def noise():
    tags = ["noise_"+n for n in MODELS]
    cores = [verify(n) for n in tags]
    assert len({f["pixels"] for f in cores}) == 1 and all(f["n"] == 2772 for f in cores)
    assert all(f["config"]["selection"] == sha(OUT/"selection.seal.json") for f in cores)
    cfg = dict(code=args(), sources={n:sha(OUT/(n+".seal.json")) for n in ["selection", *tags]})
    if ready("cm_noise", cfg):
        print("Verified: cm_noise")
        return
    chosen = load("selection")
    streams = [load(k) for k in tags]
    data = []
    for row, *stream in zip(chosen, *streams, strict=True):
        panel = Panel()
        predictions = [pack(panel, t, obs) for t, obs in enumerate(zip(*stream, strict=True))]
        assert len(predictions) == 21
        data.append(dict(source=row["source"], key=row["key"], group=row["group"], steps=predictions))
    assert len(data) == 132
    dump("cm_noise", cfg, data, frames=len(data)*21)
    print("cm_noise sealed and verified", verify("cm_noise")["frames"], flush=True)


def verify_baselines():
    nested = read(PRIOR/"nested.json")
    for subject in ("site", "epfl"):
        rows, vr = load("cm_"+subject), read(PRIOR/(subject+".json"))
        for row, old in zip(rows, vr, strict=True):
            assert old["key"] == row["key"] and old["grid"] == row["grid"]
            preds = [unpack(p) for p in row["panels"]]
            assert [p["U"] for p in preds] == old["arms"]["U"]
            if row["key"] in nested[subject]:
                assert [p["N"] for p in preds] == nested[subject][row["key"]]["N"]
        print(subject, len(rows), "U matched;", len(nested[subject]), "N records", flush=True)
    cases = {(r["source"], r["key"]):r["arms"]["S"] for r in read(PRIOR/"static.json")}
    checked = 0
    for row in load("cm_noise"):
        if row["group"] != "fresh":
            pred = unpack(row["steps"][0])
            assert pred["U"] == cases[row["source"], row["key"]]
            assert pred["N"] == nested[row["source"]][row["key"]]["N"][0]
            checked += 1
    assert checked == 60
    print("Original static inputs identical:", checked, flush=True)


if __name__ == "__main__":
    series("site")
    series("epfl")
    noise()
    verify_baselines()
