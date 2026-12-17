"""Replay original, transmitted-grid-only evidence in predeclared arms; never load a label."""
import json
from time import perf_counter

from localio import (TEMP, WORK, TEMP_SHA, WEIGHT_SHA, read, check, encode, sha, restore,
                     lock, fingerprint, np)
from causal import ThreePanels, Channel
import early

FILES = {s: WORK / (s + "-stream-private.jsonl") for s in ("site", "late", "early")}
SEAL = WORK / "stream-seal.json"


def sources():
    frozen = read(check(TEMP / "seal.json", TEMP_SHA))
    paths = {}
    for series, origin in [("site", "site"), ("late", "epfl")]:
        item = frozen[origin]["B_NMS"]
        assert item["model_sha"] == WEIGHT_SHA and item["source"] == origin
        paths[series] = check(TEMP / f"B_NMS-{origin}-private.jsonl", item["outputs"])
    assert restore(early.SEAL, [early.RAW], early.config())
    paths["early"] = early.RAW
    return paths


def config():
    return dict(code=fingerprint("localio.py", "causal.py", "sequence.py", "PROTOCOL_ko.md"),
                parent=TEMP_SHA, inputs={s: sha(p) for s, p in sources().items()})


def rows(series):
    p = sources()[series]
    if series == "early":
        yield from read(p)
    else:
        with p.open("rb") as f:
            for line in f:
                yield json.loads(line)


def results(series):
    with FILES[series].open("rb") as f:
        for line in f:
            yield json.loads(line)


def trial(series, path):
    clip, devices = None, None
    grids, past, times, costs = [], [], [], []
    start = perf_counter()
    tmp = path.with_suffix(".partial")
    site = series == "site"
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        for z in rows(series):
            cam, t, k = z["scene"], z["t"], z["grid"]
            if cam != clip:
                devices = ThreePanels() if site else Channel()
                clip, past = cam, []
            if "past" in z:
                assert z["past"] == past
            at = perf_counter()
            if site:
                info = devices.push(t, z["S"], k is not None)
                choices = info["observations"]
                assert all(info[key] is None for key in ("unique_vehicles", "facility_total", "ground_positions"))
            else:
                assert k == t == int(z["key"].split("/")[1]) and len(z["S"]) == 1
                choices = [devices.push(t, z["S"][0])]
            costs.append((perf_counter() - at) * 1.e3)
            if k is not None:
                past = (past + [t])[-2:]
                grids.append((cam, k))
                if site:
                    assert 0 <= k / 2 + 1e-8 - t < .05
            times.append(t)
            item = {s: [o[s] for o in choices] for s in ("S", "D", "H", "M", "held", "dropped")}
            if "U" in z:
                item["U"] = z["U"]
            f.write(encode(dict(key=z["key"], scene=cam, t=t, grid=k, **item)) + "\n")
    if site:
        assert grids == [("triple", k) for k in range(2461)] and len(times) == 2484
    else:
        base = 1 if series == "early" else 122
        assert grids == [(str(c), k) for c in range(6) for k in range(base, base + 121)]
    tmp.replace(path)
    return dict(frames=len(times), grid=len(grids), processing_ms=np.percentile(costs, [50, 95, 99]),
                total_seconds=perf_counter() - start)


if __name__ == "__main__":
    specs = config()
    if not restore(SEAL, FILES.values(), specs):
        summary = {}
        for s, p in FILES.items():
            summary[s] = trial(s, p)
            print(s, summary[s], flush=True)
        lock(SEAL, FILES.values(), specs, cost=summary)
    print("Temporal arms locked", sha(SEAL))
