"""Fit a 3-camera proposal from historic detections + brightness. No evaluation references."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from time import perf_counter

from localio import (HERE, CNR, CLOCK, IMAGES, IMAGES_SHA, WORK, read, save, sha, check,
                     fingerprint, lock, restore, np)
from connections import METHODS, nominations, edges, for_triple, snapshot
import cv2

cv2.setNumThreads(1)
VIEWS = range(1, 10)
MODEL = WORK / "places-private.json"
SEAL = WORK / "places-seal.json"


def config():
    return dict(parent=CNR, images=IMAGES_SHA,
                code=fingerprint("PROTOCOL_ko.md", "connections.py", "localio.py", "places.py"))


def load_inputs():
    return tuple(read(check(CLOCK / f, h)) for f, h in CNR.items())


def tone(raw, anchors):
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert gray.shape == (750, 1000)
    # Absolute illumination and per-camera dynamic range are nuisance variables.
    p10, median, p90 = np.percentile(gray[::4, ::4], [10, 50, 90])
    a = anchors[:, :2]
    b = anchors[:, 2:]
    lo = np.floor((.8*a+.2*b) * [1000, 750]).astype(int).T
    hi = np.ceil((.2*a+.8*b) * [1000, 750]).astype(int).T
    x1, y1 = lo
    x2, y2 = hi
    assert (hi > lo).all() and (lo >= 0).all() and (hi.T <= [1000, 750]).all()
    integral = cv2.integral(gray)
    amount = integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]
    return (amount / ((x2-x1)*(y2-y1)) - median) / max(p90-p10, 1.)


def fit_data(original, locations):
    fit = locations["fit_days"]
    assert len(fit) == 15 and len(locations["test_days"]) == 8 and max(fit) < min(locations["test_days"])
    points = {int(v): np.asarray(position["centers"]) for v, position in locations["cameras"].items()}
    lookup = {(int(v), row["day"], row["minute"]): row for v, p in locations["cameras"].items()
              for row in p["frames"]}
    files = []
    for v in VIEWS:
        for path in (IMAGES / f"camera{v}").rglob("*.jpg"):
            day, h, m, s = path.stem.split("_")
            assert int(s) == 0
            files.append((day, 60*int(h) + int(m), v, path))
    digest = sha256()
    traces = {v: defaultdict(dict) for v in VIEWS}
    # Only decode fit days. Hash every file against the preceding detector's image manifest.
    for (day, minute, v, path), row in zip(sorted(files), original, strict=True):
        assert (day, minute, v) == (row["day"], row["minute"], row["cam"])
        raw = path.read_bytes()
        digest.update(str((day, minute, v)).encode() + sha256(raw).digest())
        if day not in fit:
            continue
        r = lookup[v, day, minute]
        hits = np.zeros(len(points[v]))
        for i, j in r["hits"]:
            assert j < len(row["boxes"]) and hits[i] == 0
            hits[i] = 1.
        traces[v][day][minute] = hits, tone(raw, points[v])
    assert len(files) == 4073 and digest.hexdigest() == IMAGES_SHA
    assert sum(len(ds[d]) for ds in traces.values() for d in fit) == 2653
    return traces


def models(original, locations, frames, robust):
    start = perf_counter()
    traces = fit_data(original, locations)
    candidates, audit = {}, {}
    days = locations["fit_days"]
    for a, b in combinations(VIEWS, 2):
        candidates[a, b], counts = nominations(traces[a], traces[b], days)
        audit[f"{a}-{b}"] = dict(paired=counts, proposed={k: len(t) for k, t in candidates[a, b].items()})
    result, summary = {}, {}
    for key, m in frames["models"].items():
        assert m["days"] == days
        for c, x in m["locations"].items():
            assert locations["cameras"][c]["centers"] == x
        base = edges(robust["models"][key]["retained"])
        result[key] = for_triple(m["views"], candidates, base)
        summary[key] = {k: sorted(t) for k, t in result[key].items()}
    training = perf_counter() - start
    validation = []
    for row, orig in zip(frames["table"], robust["counts"], strict=True):
        key = "-".join(map(str, row["cameras"]))
        assert row["day"] in locations["test_days"] and row["span"] <= 5
        active = set(map(tuple, row["active"]))
        assert len(active) == row["local"]
        counts = {k: len(snapshot(active, graph)) for k, graph in result[key].items()}
        assert counts["R"] == orig["result"]["count"]
        validation.append(counts)
    assert len(result) == 84 and len(validation) == 4572
    return dict(models=summary, pairs=audit, estimates=validation), training, perf_counter() - start


def run():
    if not restore(SEAL, [MODEL], config()):
        data, training, elapsed = models(*load_inputs())
        save(MODEL, data)
        lock(SEAL, [MODEL], config(), n=len(data["estimates"]), training_s=training, elapsed_s=elapsed)
    print("Three-view predictions locked", sha(SEAL))


if __name__ == "__main__":
    run()
