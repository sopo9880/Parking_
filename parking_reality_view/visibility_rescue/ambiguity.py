"""Review flags are intervals, never extra detections. No frame or endpoint is published."""
from collections import deque
from common import HERE, WORK, read, save, check, sha, lock, restore, inputs, consume
from fusion import boxes, iou, np, pairs, conflict
from companion import companion, residual
from probe import high


class Review:
    def __init__(self):
        self.past = deque(maxlen=21)
        self.latest = None

    def push(self, tick, base, a, i):
        if self.latest is not None and tick != self.latest+1:
            raise ValueError("One evenly spaced stream required")
        self.latest = tick
        candidates = companion(base, a, i)
        parents = base[iou(candidates, base).argmax(axis=1)] if len(candidates) else boxes([])
        self.past.append((tick, candidates, parents))
        if not len(base) or sum(bool(len(x)) for _, x, _ in self.past) < 3:
            return 0, 0
        ticks = np.concatenate([np.full(len(c), t) for t, c, _ in self.past])
        all_c = np.vstack([c for _, c, _ in self.past])
        all_p = np.vstack([p for _, _, p in self.past])
        compatible = iou(all_c, all_c) >= .50
        attached = iou(base, all_p) >= .70
        repeated = np.zeros(len(all_c), bool)
        for ok in attached:
            if ok.sum() < 3:
                continue
            for k in np.flatnonzero(ok):
                repeated[k] |= len(set(ticks[compatible[k] & ok])) >= 3
        if not repeated.any():
            return 0, 0
        current = np.vstack([residual(base, a), residual(base, i)])
        return 1, int((iou(current, all_c[repeated]) >= .50).any())


def predict():
    consume("vr")
    consume("probe")
    config = dict(code=inputs(*(HERE / f for f in ("AMBIGUITY_ko.md", "ambiguity.py", "probe.py",
                                                  "companion.py", "fusion.py"))),
                  parent=sha(WORK / "vr.seal.json"))
    path, seal = WORK / "review.json", WORK / "review.seal.json"
    if restore(seal, [path], config):
        return
    a_rows, i_rows = high("A"), high("I")
    old = read(WORK / "nested.json")["site"]
    reasons = dict(dev=[0, 0, 0], hold=[0, 0, 0])
    data = {}
    for name in ("site", "epfl"):
        scene, record = None, []
        for row in read(WORK / (name + ".json")):
            t, key = row["grid"], row["key"]
            if t is None:
                continue
            if row["scene"] != scene:
                scene = row["scene"]
                channels = [Review() for _ in row["arms"]["U"]]
            obs = []
            for k, chan in enumerate(channels):
                u, a, i = map(boxes, (row["arms"]["U"][k], a_rows[name][key][k], i_rows[name][key][k]))
                r, v = chan.push(t, u, a, i)
                if name == "site" and key in old:
                    assert np.array_equal(boxes(old[key]["N"][k]),
                                          np.vstack([u, chan.past[-1][1]]))
                if name == "site" and t % 20 == 0 and k == 0:
                    p = pairs(a, i)
                    low = p[~(iou(p, u) >= .30).any(axis=1)]
                    rejected = conflict(low, u).any(axis=1)
                    z = reasons["dev" if t < 600 else "hold"]
                    z[0] += len(low)
                    z[1] += int(rejected.sum())
                    z[2] += len(chan.past[-1][1])
                assert r >= v
                obs.append([len(u), r, v])
            record.append([key, obs])
        data[name] = record
    save(path, data)
    lock(seal, [path], config, first=reasons)


def scores(x, truth, flags):
    assert flags.shape == truth.shape and np.isin(flags, [0, 1]).all()
    covered = (x <= truth) & (truth <= x+flags)
    return dict(reviewed=int(flags.sum()), by_panel=flags.sum(axis=0).tolist(),
                correctable=int((covered & (x != truth)).sum()), covers=int(covered.sum()),
                triple_covered=int(covered.all(axis=1).sum()), wider_on_exact=int(((x == truth) & flags).sum()),
                forced_high_ae=int(abs(x+flags-truth).sum()))


def evaluate():
    doc = consume("review")
    data = read(WORK / "review.json")
    from score_series import references, labels
    y = references()[0][30:]
    assert len(data["site"]) == 2461 and len(data["epfl"]) == 726
    rows = np.array([o for _, o in data["site"]])[600::20]
    x, r, v = rows.transpose(2, 0, 1)
    assert x.shape == y.shape == (94, 3)
    flags = dict(none=np.zeros_like(x), all=np.ones_like(x))
    for name, z in (("R", r), ("V", v)):
        flags[name] = z
        flags[name + "_panel"] = np.roll(z, 1, axis=1)
        flags[name + "_shift"] = np.roll(z, 47, axis=0)
    out = dict(first=doc["first"], hold={k: scores(x, y, z) for k, z in flags.items()})
    gt = labels()
    file_rows = [(k, obs[0]) for k, obs in data["epfl"] if k in gt]
    assert len(file_rows) == 649
    out["epfl"] = dict(n=len(file_rows), R=sum(v[1] for _, v in file_rows), V=sum(v[2] for _, v in file_rows))
    assert out["hold"]["none"]["forced_high_ae"] == 217
    save(WORK / "review_scores.json", out, True)
    print("Nested pre-filter, rejected, N extras:", out["first"])
    print("EPFL", out["epfl"])
    for name, z in out["hold"].items():
        print(name, z["by_panel"], "recoverable/triple/forced", z["correctable"],
              z["triple_covered"], z["forced_high_ae"])


if __name__ == "__main__":
    predict()
    evaluate()
