"""Post hoc geometry guard; inspect only previously sealed image anchors and proposal graphs."""
from collections import Counter, defaultdict
from itertools import combinations

from localio import WORK, check, read, save, sha, lock, restore, fingerprint, np
from connections import edges, components, snapshot
import places

SEAL = WORK / "neighbour-seal.json"
MODEL = WORK / "neighbour-private.json"


def config():
    assert restore(places.SEAL, [places.MODEL], places.config())
    return dict(parent=sha(places.SEAL),
                code=fingerprint("FOLLOWUP_ko.md", "neighbours.py", "connections.py", "localio.py"))


def send(x, target, i, j, landmarks):
    """Interpolate using the locally closest containing triangle, never extrapolate."""
    a, b = zip(*sorted(landmarks))
    if len(a) < 3 or len(set(a)) != len(a) or len(set(b)) != len(b):
        return "few"
    all_t = np.array(list(combinations(range(len(a)), 3)))
    src, dst = x[np.array(a)[all_t]], target[np.array(b)[all_t]]
    m = np.ones((len(src), 3, 3))
    m[:, :2] = src.transpose(0, 2, 1)
    other = m.copy()
    other[:, :2] = dst.transpose(0, 2, 1)
    valid = (abs(np.linalg.det(m)) > 1e-8) & (abs(np.linalg.det(other)) > 1e-8)
    if not valid.any():
        return "outside"
    weights = np.linalg.inv(m[valid]) @ np.r_[x[i], 1.]
    inside = (weights >= -1e-9).all(axis=1)
    if not inside.any():
        return "outside"
    dist2 = ((src[valid][inside]-x[i])**2).sum(axis=(1, 2))
    k = np.argmin(dist2)
    proposal = weights[inside][k] @ dst[valid][inside][k]
    d = ((target-proposal)**2).sum(axis=1)
    winners = np.flatnonzero(d <= d.min()+1e-8)
    return "keep" if list(winners) == [j] else "mismatch"


def judge(points, links, candidate):
    (u, i), (v, j) = candidate
    landmarks = [(a, b) for (c, a), (d, b) in links if (c, d) == (u, v)]
    if len(landmarks) < 3:
        return "few"
    ab = send(points[u], points[v], i, j, landmarks)
    ba = send(points[v], points[u], j, i, [(b, a) for a, b in landmarks])
    return next(k for k in ("few", "outside", "mismatch", "keep") if k in (ab, ba))


def guard(points, links, proposal):
    if not links <= proposal:
        raise ValueError("Cannot change the robust baseline")
    status = {e: judge(points, links, e) for e in proposal-links}
    keep = set(links)
    for members in components({x for edge in proposal for x in edge}, proposal):
        extra = set(combinations(members, 2))-links
        if all(status[e] == "keep" for e in extra):
            keep.update(extra)
        else:
            for e in extra:
                if status[e] == "keep":
                    status[e] = "component"
    assert links <= keep <= proposal
    return keep, Counter(status.values())


def run():
    if not restore(SEAL, [MODEL], config()):
        old = read(places.MODEL)
        _, locations, frames, _ = places.load_inputs()
        points = {}
        for c, position in locations["cameras"].items():
            boxes = np.asarray(position["centers"])
            points[int(c)] = (boxes[:, :2]+boxes[:, 2:]) * [.5*1000, .5*750]
        totals = defaultdict(Counter)
        graphs, links, validation = {}, {}, []
        for key, models in old["models"].items():
            graphs[key] = {}
            for method, raw in (("T", "B"), ("TN", "N")):
                groups, stats = guard(points, edges(models["R"]), edges(models[raw]))
                totals[method].update(stats)
                graphs[key][method] = groups
            links[key] = {m: sorted(e) for m, e in graphs[key].items()}
        for row in frames["table"]:
            key = "-".join(map(str, row["cameras"]))
            active = set(map(tuple, row["active"]))
            validation.append({k: len(snapshot(active, e)) for k, e in graphs[key].items()})
        assert len(links) == 84 and len(validation) == 4572
        save(MODEL, dict(models=links, estimates=validation, reasons=totals))
        lock(SEAL, [MODEL], config(), n=len(validation))
    print("Local geometry locked", sha(SEAL), read(MODEL)["reasons"])


if __name__ == "__main__":
    run()
