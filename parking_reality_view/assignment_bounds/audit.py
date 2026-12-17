"""Independent partition/feasibility audits and preregistered post-primary checks."""
from ab_store import WORK, load, code, pinned, put, sha, source
from score import checked_data, targets
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from io import BytesIO
import zipfile
import numpy as np

SCORES = "30ef942418eeb62e465a6ffb87f43df99d854c83dda15ed9cdcd7f5541d35a68"
STRESS = "960c4e92f0b34c2c3f7c632c1f8e15d3f879617ae3bf5fb0fa058d6c60898e4f"


def rebuild(proposals, base=()):
    # Merge connected sets directly; do not use the predictor's graph traversal.
    edges = set(proposals) | set(base)
    components = []
    for c,i,d,j in edges:
        blob = {(c,i), (d,j)}
        for old in components[:]:
            if blob & old:
                components.remove(old)
                blob |= old
        components.append(blob)
    result = set(base)
    for blob in components:
        implied = {i+j for i,j in combinations(sorted(blob), 2)}
        if len(set(c for c,_ in blob)) == len(blob) and implied <= edges:
            result.update(implied)
    return result


def edges(groups):
    return {tuple(i+j) for g in groups for i,j in combinations(g, 2)}


@lru_cache(maxsize=80000)
def extra(capacity):
    # Enumerate the number and mix of new slots. For each view independently,
    # put definite states into matching slots before using any flexible ones.
    n = max(max(0, size-total) for size, _, _, total, _, _ in capacity)
    while n <= sum(c[0] for c in capacity):
        for moving in range(n+1):
            for size, s, m, h, hs, hm in capacity:
                unfilled = max(0, s-hs-(n-moving)) + max(0, m-hm-moving)
                if unfilled > h-hs-hm or size > h+n:
                    break
            else:
                return n
        n += 1
    raise AssertionError("No feasible completion")


def search(tri, tags, locked, motion):
    singles = {c: list(tags[c] if motion else "?"*len(tags[c])) for c in tri}
    slots = {c: [] for c in tri}
    for g in locked:
        missing = set(tri)
        needed = set()
        for c, i in g:
            missing.remove(c)
            needed.add(singles[c][i])
            singles[c][i] = None
        needed.discard("?")
        if len(needed) == 2:
            return None
        for c in missing:
            slots[c].append(next(iter(needed), "?"))
    caps = []
    for c in tri:
        free = [a for a in singles[c] if a]
        h = slots[c]
        caps.append((len(free), free.count("S"), free.count("M"), len(h), h.count("S"), h.count("M")))
    return [len(locked)+extra(tuple(caps)), len(locked)+sum(x[0] for x in caps)]


def inspect(row, tri, pred, labels):
    tags = row["marks"]
    n = sum(len(tags[c]) for c in tri)
    assert pred["raw"] == [max(len(tags[c]) for c in tri), n]
    assert pred["W"] == search(tri, tags, [], True)
    if labels is None:
        return {}
    union = set().union(*(labels[c] for c in tri))
    truth = set()
    for a,b in combinations(tri, 2):
        index = {k:j for j,k in enumerate(labels[b])}
        truth.update((a, i, b, index[key]) for i,key in enumerate(labels[a]) if key in index)
    opposite = {(a,i,b,j) for a,i,b,j in truth if tags[a][i]+tags[b][j] in ("MS","SM")}
    stats = Counter(n=1, raw=n, truth=len(union), pairs=len(truth),
                    opposite_rows=int(bool(opposite)), opposite=len(opposite))
    new = set()
    if "groups" in pred:
        g = pred["groups"]
        assert pred["lock"] == search(tri, tags, g["P"], False)
        assert pred["Q"] == search(tri, tags, g["P"], True)
        current = {}
        for method in "ACDEVP":
            candidates = row["calls"].get("V" if method == "P" else method, [])
            links = rebuild([tuple(e) for e in candidates if e[0] in tri and e[2] in tri],
                            current["D"] if method == "P" else ())
            assert links == edges(g[method])
            current[method] = links
            # Number of cliques = number of first vertices of accepted components.
            starts = {e[:2] for e in links} - {e[2:] for e in links}
            ends = {e[2:] for e in links}
            value = n - len(ends)
            assert len(starts) == len(g[method]) and pred["counts"][method] == value
            delta = value-len(union)
            wrong = links-truth
            tally = dict(abs=abs(delta), exact=not delta, links=len(links), correct=len(links & truth),
                         wrong=len(wrong), missed=len(truth-links), joint=links==truth,
                         deceptive=bool(wrong) and not delta, over=delta>0, under=delta<0)
            tally["high"] = tally.pop("over")
            tally["low"] = tally.pop("under")
            stats.update({method+"_"+k:int(v) for k,v in tally.items()})
        new = current["P"] - current["D"]
        stats.update(new_correct=len(new & truth), new_wrong=len(new-truth))
    for m in ("raw","W","lock","Q"):
        if m not in pred:
            continue
        reject = (m in ("W","Q") and opposite) or (m in ("lock","Q") and current["P"]-truth)
        b = pred[m]
        hit = b is not None and b[0] <= len(union) <= b[1]
        stats.update({m+"_invalid":int(bool(reject)), m+"_outside":int(not hit),
                      m+"_infeasible":int(b is None), m+"_false_safety":int(bool(reject) and hit)})
        if b is not None:
            stats.update({m+"_width":b[1]-b[0],m+"_smaller":int(b[1]-b[0] < n-pred["raw"][0])})
    return stats, new, opposite


def native_labels(f, scene):
    files = sorted(s for s in f.namelist() if s.startswith(scene+"/") and s.endswith("/gt/gt.txt"))
    frames, prefix = [], set()
    for member in files:
        x = np.loadtxt(BytesIO(f.read(member)), delimiter=",", usecols=range(6), ndmin=2)
        x = x[(x[:, 4]>0) & (x[:, 5]>0)]
        prefix.update(map(int, x[x[:, 0]<=900, 1]))
        keep = defaultdict(list)
        for t,key,a,b,w,h in x[x[:, 0]>=991]:
            if int(t)%5 in (1,0,3):
                keep[int(t)].append(((a+w/2)/1920, (b+h)/1080, int(key)))
        frames.append({k:[u[2] for u in sorted(v,key=lambda r:r[:2])] for k,v in keep.items()})
    return frames, prefix


def stress(summary, conditions, views, labels, family):
    for treatment, delay in (("standard",0),("noise",0),("lag100",1),("lag300",3)):
        out = summary[family][treatment]
        for t, a, i, b, j in conditions[treatment]:
            frame = 991+5*t
            assert t >= 3 and views[a][frame] == labels[t][a]
            ok = views[a][frame][i] == views[b][frame-delay][j]
            out.update(links=1, correct=int(ok), wrong=int(not ok))
        for t in range(3, len(labels)):
            frame = 991+5*t
            for a,b in combinations(range(len(views)), 2):
                left = set(labels[t][a])
                out.update(possible=len(left & set(labels[t][b])),
                           available=len(left & set(views[b].get(frame-delay, []))))


def bottleneck(counter, row, labels, t, valid):
    marks = row["marks"]
    accepted = {k:set(map(tuple, v)) for k,v in row["calls"].items()}
    for a,b in combinations(range(len(marks)), 2):
        left, right = labels[t][a], labels[t][b]
        for k in set(left) & set(right):
            counter["both"] += 1
            if t < 2 or not all(valid[u] and k in labels[u][a] and k in labels[u][b]
                                for u in (t-1,t-2)):
                continue
            counter["past"] += 1
            i, j = left.index(k), right.index(k)
            if marks[a][i] != "M" or marks[b][j] != "M":
                continue
            counter["moving"] += 1
            for method in "CEV":
                if (a,i,b,j) not in accepted[method]:
                    break
                counter[method] += 1


def audit():
    checked_data()
    loaded = load(pinned(WORK/"scores.json", SCORES))
    assert loaded["code"] == code(["score.py"])
    r = load(pinned(WORK/"stress-seal.json", STRESS))
    assert r["code"] == code(["DIAGNOSTIC_ko.md","stress.py"])
    assert r["original"] == sha(WORK/"predictions.json")
    perturbed = load(pinned(WORK/"stress.json.gz", r["records"]))
    data = loaded["metrics"]
    check = defaultdict(Counter)
    counts = Counter()
    funnels = {k:Counter(dict.fromkeys(["both","past","moving","C","E","V"],0)) for k in ("O","N","road")}
    shakes = {k:{j:Counter(links=0, correct=0, wrong=0) for j in ("standard","noise","lag100","lag300")}
              for k in ("O","N")}
    events = defaultdict(set)
    prefix_seen = set()
    with zipfile.ZipFile(source("synth")) as z:
        for scene, typ, place, labels, _, _ in targets():
            record = load(WORK/(scene+".json.gz"))
            valid = [all(len(set(ids)) == len(ids) for ids in sample) for sample in labels]
            if typ in shakes:
                views, seen = native_labels(z, scene)
                prefix_seen.update((scene, x) for x in seen)
                stress(shakes, perturbed[scene], views, labels, typ)
            for t, row in enumerate(record["rows"]):
                if not valid[t]:
                    counts["road_rows_removed"] += len(record["triples"])
                    continue
                if typ in funnels:
                    bottleneck(funnels[typ], row, labels, t, valid)
                for tri, pred in zip(record["triples"], row["predictions"], strict=True):
                    value, added, conflicts = inspect(row, tri, pred, labels[t])
                    check[typ].update(value)
                    counts["verified"] += 1
                    counts["ranges"] += 4 if typ in funnels else 2
                    if typ in funnels:
                        counts["graphs"] += 6
                    for purpose, subset in (("new",added),("opposite",conflicts)):
                        for a,i,b,j in subset:
                            # The scene identifier stays in memory, never in the public summary.
                            assert labels[t][a][i] == labels[t][b][j]
                            events[typ+"_"+purpose].add((scene,t,a,b,labels[t][a][i]))
            print(scene, counts["verified"], flush=True)
    for k, v in check.items():
        for key, n in v.items():
            assert n == data["primary"][k][key], (k,key,n,data["primary"][k][key])
            counts["fields"] += 1
    for k in ("O", "N"):
        assert all(shakes[k][x]["possible"] == shakes[k]["standard"]["possible"] for x in shakes[k])
    for row in load(WORK/"site.json.gz")["rows"]:
        inspect(row, (0,1,2), row["predictions"][0], None)
        counts["site"] += 1
        counts["ranges"] += 2
    unique = {}
    for k, seq in events.items():
        ids = {(s,i) for s,_,_,_,i in seq}
        unique[k] = dict(pair_times=len(seq), camera_tracks=len({(s,a,b,i) for s,_,a,b,i in seq}),
                         scene_tracks=len(ids), scenes=len({s for s,_ in ids}),
                         max_time_frequency=max(Counter((s,i) for s,_,_,_,i in seq).values()))
        if k.startswith("O_"):
            unique[k]["seen_in_development"] = len(ids & prefix_seen)
    out = dict(counts=counts, repeated=unique, chain=funnels, jitter=shakes)
    result = put("audit.json", dict(scores=SCORES, stress=STRESS, code=code(["audit.py"]), audit=out))
    print(result, out)


if __name__ == "__main__":
    audit()
