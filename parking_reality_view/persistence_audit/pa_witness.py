"""Secondary PA01-W, fixed before the new blocks. Never treats another detector as truth."""
from collections import defaultdict, deque
import json

from pa_io import WORK, HERE, sha, restore, read, save, lock, np
from pa_core import Panel, boxes, match
from pa_predict import forecast, outputs
from pa_extend import verify, SEAL
from op_transfer import images
from fusion import add
from direct import restore as prior, paths


def load_rf(subject):
    key = "site" if subject=="site" else "public"
    stamp = prior("C960",key)
    assert stamp["config"]["model"]["parameters"]["imgsz"] == 960
    path = paths("C960",key)[0]
    rf = {}
    with path.open("rb") as f:
        for v in map(json.loads,f):
            if v["source"]!=subject:
                continue
            for j,x in enumerate(v["det"]):
                rf[v["key"],j] = boxes([p for p in x if p[2]>p[0] and p[3]>p[1]])
    assert len(rf)==(498 if subject=="site" else 726)
    return rf


def extension(rows):
    states = defaultdict(Panel)
    out = []
    for r,im in zip(rows,images(rows),strict=True):
        unit = r["source"]+"/"+str(r["block"])
        arms,trace = states[unit].push(r["index"],im,r["base"])
        out.append(dict(unit=unit, tick=r["index"],grid=r["index"],main=True,key=r["key"],
                        source=r["source"],index=r["index"],day=r["day"],arms=arms,trace=trace))
    return out


def approved(extras, past):
    """Uses only R detections from the two anchor steps and the corresponding earlier RF masks."""
    chosen = []
    for q in extras:
        found = False
        for j in range(len(past)-1):
            now, support = past[j]
            old, before = past[j+1]
            ix = np.flatnonzero((q==now).all(axis=1))
            if not len(ix):
                continue
            links, roots = match(now,old,.55)
            candidates = {i:k for i,k in zip(links,roots,strict=True) if i in ix}
            if not candidates:
                continue
            found = True
            if any(i in support and k in before for i,k in candidates.items()):
                chosen.append(q)
            break
        assert found
    return boxes(chosen)


def enrich(rows,rf):
    history = defaultdict(lambda:deque(maxlen=3))
    for r in rows:
        prior_views = history[r["unit"]]
        d = r["arms"]
        base = boxes(d["R"])
        for key,arm in (("C","V"), ("G","W")):
            extras = boxes(d[key])[len(base):]
            d[arm] = np.vstack((base,approved(extras,prior_views)))
        # Only after making the W decision can the current independent detector be added.
        f = boxes(rf[r["key"],r["index"]])
        d["F"], d["J"] = f, add(base,f)
        if r["main"]:
            prior_views.appendleft((base,set(match(base,f,.50)[0].tolist())))
    return rows


FILE, STAMP = WORK/"w-results.json", WORK/"w-results.seal.json"


def config():
    return dict(new=sha(SEAL),code={s:sha(HERE/s) for s in ("pa_witness.py","pa_core.py","WITNESS_ko.md")},
                forecast={s:sha(outputs(s)[1]) for s in ("site","epfl","fresh")},
                rf={s:sha(paths("C960",s)[1]) for s in ("site","public")})


def witness():
    if not restore(STAMP,[FILE],config()):
        raise FileNotFoundError("Run pa_witness first")
    return read(FILE)


def run():
    cfg = config()
    if restore(STAMP,[FILE],cfg):
        print("Sealed secondary study verified; skipping")
        return
    result = {}
    for subject in ("site","epfl"):
        result[subject] = enrich(forecast(subject),load_rf(subject))
    more = verify()
    rf = {(v["key"],v["index"]):v["rf"] for v in more}
    assert len(rf)==612
    result["fresh"] = enrich(forecast("fresh"),rf)
    result["extension"] = enrich(extension(more[432:]),rf)
    save(FILE,result)
    lock(STAMP,[FILE],cfg)
    print("Additional study locked:",{s:len(v) for s,v in result.items()},flush=True)


if __name__ == "__main__":
    run()
