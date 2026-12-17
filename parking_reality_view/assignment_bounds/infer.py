"""AB01: predict without cross-camera ID columns or a manually entered layout."""
from ab_store import (WORK, SOURCES, source, old_model, sha, code, load, put, frozen)
from collections import defaultdict
from io import BytesIO
from itertools import combinations
from time import perf_counter
import json
import zipfile

import numpy as np
from constraints import predict
from trajectories import align, trace, witness


def sorted_points(data, width, height, n):
    """Convert x, y, w, h to bottom-centres in screen-width units, grouped by frame."""
    if data.ndim != 2 or data.shape[1] != 5:
        raise ValueError("Only frame,x,y,w,h")
    idx, x, y, w, h = data.T
    eligible = np.flatnonzero((w > 0) & (h > 0))
    x = (x + .5*w)/width
    y = (y+h)/height
    assert np.all(idx == idx.astype(int)) and idx.min() >= 1 and idx.max() <= n
    order = eligible[np.lexsort((y[eligible], x[eligible], idx[eligible]))]
    p = np.column_stack((x[order], y[order]*(height/width)))
    lengths = np.bincount(idx[order].astype(int)-1, minlength=n)
    return np.split(p, lengths.cumsum()[:-1])


def synthetic():
    with zipfile.ZipFile(source("synth")) as f:
        files = sorted(n for n in f.namelist() if n.endswith("/gt/gt.txt"))
        names = sorted({s.split("/")[0] for s in files})
        assert len(files) == 136 and len(names) == 24
        for name in names:
            cameras = []
            for member in [s for s in files if s.startswith(name+"/")]:
                obs = np.loadtxt(BytesIO(f.read(member)), delimiter=",", ndmin=2, usecols=(0, 2, 3, 4, 5))
                cameras.append(sorted_points(obs, 1920, 1080, 1800))
            yield name, cameras, 10, list(range(990, 1800, 5))


def road():
    raw = np.loadtxt(source("road"), usecols=(0, 2, 3, 4, 5, 6))
    assert set(raw[:, 0]) == {1, 2, 3, 4}
    views = [sorted_points(raw[raw[:, 0] == i, 1:], 3840, 2160, 9000) for i in range(1, 5)]
    return "RoundaboutHD", views, 15, [(15*i+1)//2 for i in range(660, 1200)]


def geometry(name, views, paths, ticks):
    """Use old C and D. Check every C against the frozen model, including shifted-test support."""
    model = old_model(name)
    assert model["views"] == len(views)
    pairs = list(combinations(range(len(views)), 2))
    assert len(model["pairs"]) == len(pairs)
    calls = [dict(C=[], D=[], E=[], V=[], shifted=[]) for _ in ticks]
    for a, b in pairs:
        spec = model["pairs"][f"{a}-{b}"]
        h = spec["train"]["H"]
        assert spec["train"]["lag"] == 0
        old = spec["nominations"]
        matched = [align(views[a][i], views[b][i], h) for i in ticks]
        assert [(t, i, j) for t, table in enumerate(matched) for i, j in sorted(table)] == sorted(
            tuple(edge) for edge in old["C"])
        delayed = [align(views[a][i], views[b][ticks[t-10]], h) if t >= 10 else {}
                   for t, i in enumerate(ticks)]
        for m in "CD":
            for t, i, j in old[m]:
                calls[t][m].append((a, i, b, j))
        for t, call in enumerate(calls):
            e, v = witness(matched, paths[a], paths[b], t)
            call["E"].extend((a, i, b, j) for i, j in e)
            call["V"].extend((a, i, b, j) for i, j in v)
            if t >= 12:
                _, w = witness(delayed, paths[a], paths[b], t, 10)
                call["shifted"].extend((a, i, b, j) for i, j in w)
    return calls


def rows(name, views, rate, ticks, use_links):
    paths = [trace(s, rate, ticks) for s in views]
    calls = geometry(name, views, paths, ticks) if use_links else None
    combs = list(combinations(range(len(views)), 3))
    table = []
    for t, tick in enumerate(ticks):
        marks = [s[t][0] for s in paths]
        by = defaultdict(lambda: dict(C=[], D=[], E=[], V=[]))
        if calls is not None:
            for k in "CDEV":
                for e in calls[t][k]:
                    by[e[0], e[2]][k].append(e)
        groups = []
        for tri in combs:
            edges = None
            if calls is not None:
                slices = [by[p] for p in combinations(tri, 2)]
                edges = {k: [e for p in slices for e in p[k]] for k in "CDEV"}
            groups.append(predict({c: marks[c] for c in tri}, edges))
        table.append(dict(marks=marks, calls=calls[t] if use_links else None, predictions=groups))
    return dict(triples=combs, rows=table)


def projections():
    raw = load(source("projection"))
    for name, rows_ in raw.items():
        if len(rows_) == 1:
            continue
        views = [[np.asarray(frame[c], float).reshape(-1, 2)/864 for frame in rows_] for c in range(3)]
        yield "projection"+name, views, 1, list(range(1, len(rows_)))


def field():
    """No cross-view links. No assertion of exposure sync or of physical identity."""
    ticks, views = [], [[], [], []]
    with source("site").open(encoding="utf8") as f:
        for line in f:
            tick, obs = json.loads(line)
            if not 6500 <= tick <= 12300 or tick % 2:
                continue
            ticks.append(tick)
            for stream, boxes in zip(views, obs, strict=True):
                b = np.asarray(boxes).reshape(-1, 6)
                stream.append(np.column_stack((b[:, [0, 2]].mean(1), b[:, 3]))/864)
    assert ticks == list(range(6500, 12301, 2))
    positions = dict(per_view_bottom_xy_over_width=[[x.tolist() for x in s] for s in views],
                     status="no_independent_sync_or_fusion_truth", unique_count=None, world_positions=None)
    return views, positions


def generate():
    if (WORK/"predictions.json").is_file():
        frozen()
        print("Verified existing freeze", sha(WORK/"predictions.json"))
        return
    start = perf_counter()
    parts = {}

    def record(name, payload):
        key = name+".json.gz"
        parts[key] = put(key, payload)
        print(name, len(payload.get("rows", [])), "sealed", round(perf_counter()-start, 1), flush=True)

    for params in synthetic():
        record(params[0], rows(*params, True))
    params = road()
    record(params[0], rows(*params, True))
    for params in projections():
        record(params[0], rows(*params, False))
    views, private = field()
    record("site", dict(**rows("site", views, 5, list(range(len(views[0]))), False), **private))
    assert len(parts) == 38
    digest = put("predictions.json", dict(code=code(), sources=SOURCES, parts=parts))
    frozen()
    print("AB01 blinded decisions", digest, flush=True)


if __name__ == "__main__":
    generate()
