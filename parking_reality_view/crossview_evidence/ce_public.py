"""No occupancy labels, ground truth patches, shared IDs, or test pixels enter fitting."""
from ce_io import (sys, np, HERE, ROOT, EB, WORK, T_PIN, T_SEAL, VIEWS, load, check,
                   pin, sha, stage, write_stage)
from collections import defaultdict
from itertools import combinations
from hashlib import sha256

sys.path.insert(0, str(ROOT / "evidence_bridge"))
from localio import IMAGES, IMAGES_SHA, CNR  # noqa: E402
from places import load_inputs  # noqa: E402
from connections import aligned, edges, snapshot, preserve  # noqa: E402
from neighbours import guard  # noqa: E402
from change import intensity, propose, members  # noqa: E402
import cv2  # noqa: E402

cv2.setNumThreads(1)
METHODS = ("T", "X", "N", "O", "L", "G")
PARTS = ("PROTOCOL_ko.md", "ce_io.py", "ce_public.py", "change.py")


def config():
    parents = ("localio.py", "places.py", "connections.py", "neighbours.py")
    return dict(inputs=CNR, images=IMAGES_SHA, baseline=T_PIN, seal=T_SEAL, code=pin(PARTS),
                reused={f: sha(ROOT / "evidence_bridge" / f) for f in parents})


def baseline():
    old = load(check(EB / "neighbour-seal.json", T_SEAL))
    assert old["outputs"]["neighbour-private.json"] == T_PIN
    return load(check(EB / "neighbour-private.json", T_PIN))


def patches(raw, anchors):
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert gray.shape == (750, 1000)
    img = intensity(gray)
    a, b = anchors[:, :2], anchors[:, 2:]
    lo = np.floor((.82*a+.18*b)*[1000, 750]).astype(int)
    hi = np.ceil((.18*a+.82*b)*[1000, 750]).astype(int)
    assert (lo >= 0).all() and (hi <= [1000, 750]).all() and (hi > lo).all()
    return np.array([cv2.resize(img[y:v, x:u], (12, 8), interpolation=cv2.INTER_AREA)
                     for (x, y), (u, v) in zip(lo, hi, strict=True)]).reshape(len(a), 96)


def training(original, pos):
    fit = pos["fit_days"]
    assert len(set(fit)) == 15 and len(pos["test_days"]) == 8 and max(fit) < min(pos["test_days"])
    points = {int(c): np.asarray(x["centers"]) for c, x in pos["cameras"].items()}
    assert sum(map(len, points.values())) == 578
    lookup = {(int(c), r["day"], r["minute"]): r for c, x in pos["cameras"].items()
              for r in x["frames"] if r["day"] in fit}
    files = []
    for c in VIEWS:
        for f in (IMAGES / f"camera{c}").rglob("*.jpg"):
            d, h, m, s = f.stem.split("_")
            assert int(s) == 0
            files.append((d, 60*int(h) + int(m), c, f))
    manifest = sha256()
    views = {c: defaultdict(dict) for c in VIEWS}
    used = 0
    for (d, m, c, f), row in zip(sorted(files), original, strict=True):
        assert (d, m, c) == (row["day"], row["minute"], row["cam"])
        raw = f.read_bytes()
        manifest.update(str((d, m, c)).encode() + sha256(raw).digest())
        if d not in fit:
            continue  # manifest check only
        occ = np.zeros(len(points[c]))
        for i, j in lookup[c, d, m]["hits"]:
            assert not occ[i] and j < len(row["boxes"])
            occ[i] = 1.
        views[c][d][m] = (patches(raw, points[c]), occ)
        used += 1
    assert used == len(lookup) == 2653 and len(files) == 4073 and manifest.hexdigest() == IMAGES_SHA
    return views, {c: (x[:, :2]+x[:, 2:])*[500, 375] for c, x in points.items()}


def transitions(a, b):
    pairs = sorted(aligned(a, b))
    for n, (t, u) in enumerate(pairs):
        for p, q in pairs[n+1:n+5]:
            if 0 < p-t <= 180 and 0 < q-u <= 180:
                yield t, p, u, q


def distance(row, other):
    grid, presence = row
    grid2, presence2 = other
    d = grid2-grid
    return np.mean(abs(d), axis=1), abs(presence-presence2), abs(d.mean(axis=1))


def nominate(va, vb, days):
    windows = {m: [] for m in METHODS[1:-1]}
    sizes = []
    for group in (days[:7], days[7:]):
        choices = defaultdict(list)
        for k, day in enumerate(group):
            a, b, shifted = va[day], vb[day], vb[group[(k+1) % len(group)]]
            def alt(u):
                return shifted[min(shifted, key=lambda m: (abs(u-m), m))]
            for t, p, u, q in transitions(a, b):
                left, right = distance(a[t], a[p]), distance(b[u], b[q])
                for i, m in enumerate(("X", "O", "L")):
                    choices[m].append((left[i], right[i], k))
                choices["N"].append((left[0], distance(alt(u), alt(q))[0], k))
        sizes.append(len(choices["X"]))
        if sizes[-1] < 25:
            return {m: set() for m in windows}, dict(n=sizes)
        for m in windows:
            windows[m].append(tuple(np.asarray(v) for v in zip(*choices[m])))
    proposals, audit = {}, dict(n=sizes)
    for m, blocks in windows.items():
        raw, audit[m] = propose(blocks)
        proposals[m] = members(raw)
    return proposals, audit


def models(pts, triples, old, proposed):
    graphs = {}
    for key, data in triples["models"].items():
        cams = sorted(data["views"])
        base = edges(old["models"][key]["T"])
        g = dict(T=base)
        for method in METHODS[1:-1]:
            new = {((a, i), (b, j)) for a, b in combinations(cams, 2)
                   for i, j in proposed[a, b][method]}
            g[method] = preserve(base, new)
        g["G"], _ = guard(pts, base, g["X"])
        assert g["T"] <= g["G"] <= g["X"]
        graphs[key] = g
    return graphs


def run():
    cfg = config()
    if (WORK / "public.seal.json").exists():
        stage("public", cfg)
        print("Previous public predictions verified")
        return
    original, locations, triples, _ = load_inputs()
    old = baseline()
    views, pts = training(original, locations)
    candidates, stats = {}, {}
    for a, b in combinations(VIEWS, 2):
        candidates[a, b], stats[str((a, b))] = nominate(views[a], views[b], locations["fit_days"])
    g = models(pts, triples, old, candidates)
    counts = []
    for t, r in zip(triples["table"], old["estimates"], strict=True):
        assert t["day"] in locations["test_days"] and 0 <= t["span"] <= 5
        views = g["-".join(map(str, t["cameras"]))]
        active = set(map(tuple, t["active"]))
        assert len(active) == t["local"]
        count = {m: len(snapshot(active, links)) for m, links in views.items()}
        assert count["T"] == r["T"]
        counts.append(count)
    assert (len(g), len(counts)) == (84, 4572)
    frozen = {k: {m: sorted(v) for m, v in by.items()} for k, by in g.items()}
    nominations = {str(p): {m: sorted(v) for m, v in by.items()} for p, by in candidates.items()}
    write_stage("public", cfg, dict(models=frozen, estimates=counts, audit=stats, proposals=nominations))
    print("Unlabelled predictions sealed:", len(g), len(counts))


if __name__ == "__main__":
    run()
