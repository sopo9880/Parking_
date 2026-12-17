"""Predict on sealed priors, then lock predictions before importing any scoring module."""
from collections import Counter, defaultdict
from time import perf_counter

from pa_io import (WORK, history, fresh, raw_frames, lock, restore, save, read, run_cfg, np, cv)
from pa_core import Panel, gray, compare, match, boxes
from op_core import compose


def source(subject):
    if subject == "fresh":
        from op_transfer import images
        rows = fresh()
        return rows, (((r["key"], r["index"]), im)
                      for r, im in zip(rows, images(rows), strict=True))
    rows = history(subject)
    return rows, raw_frames(subject)


def sequential(subject):
    rows, stream = source(subject)
    meta = {(r["key"], r["index"]):r for r in rows}
    assert len(meta) == len(rows)
    gray_by_key = {k:gray(im) for k, im in stream}
    assert meta.keys() == gray_by_key.keys()
    pending = defaultdict(list)
    for r in rows:
        if subject == "site":
            unit, tick = str(r["index"]), r["t"]
        elif subject == "epfl":
            unit, tick = str(r["scene"]), r["grid"]
        else:
            unit, tick = r["source"]+"/"+str(r["block"]), r["index"]
        pending[unit].append((tick,r))
    for unit, seq in sorted(pending.items()):
        state, control = Panel(), Panel()
        last_regular = None
        for t,r in sorted(seq, key=lambda v:v[0]):
            im = gray_by_key.pop((r["key"],r["index"]))
            grid = r["grid"] if subject!="fresh" else r["index"]
            main = subject!="site" or (grid is not None and grid%20==0)
            if main:
                step = 20 if subject=="site" else 1
                assert last_regular is None or grid-last_regular == step
                last_regular = grid
            if subject == "fresh":
                arr = boxes(r["base"])
                arms = {"B":arr}
            else:
                original = compose(r)
                arr = original["H"]
                arms = {a:original[a] for a in ("U","B","P")}
            # Paired diagnostics before seeing the next frame. No target labels.
            challenges = []
            if len(state.recent) >= 2 and main and subject != "site":
                (older_im, older), (prev_im,prev) = list(state.recent)[-2:]
                a, b = match(prev, older, .55)
                challenges = [[int(i), int(j), compare(prev_im,im,prev[i])]
                              for i,j in zip(a,b,strict=True)]
            cand, trace = state.push(t, im, arr, main)
            arms.update(cand)
            if subject != "fresh":
                arms["TB"] = control.push(t,im,arms["B"],main)[0]["T"]
            yield dict(unit=unit, tick=t, grid=grid, main=main, key=r["key"], source=r["source"],
                       index=r["index"], day=r.get("day"), arms=arms, trace=trace,
                       challenges=challenges)
    assert not gray_by_key


def outputs(subject):
    # Raw model observations (fresh.json) and derived boxes have independent seals.
    area = WORK/"temporal"
    return area/(subject+".json"), area/(subject+".seal.json")


def forecast(subject):
    path, seal = outputs(subject)
    if not restore(seal, [path], run_cfg(subject)):
        raise FileNotFoundError("Missing frozen observations for "+subject)
    return read(path)


def run(subject):
    path, seal = outputs(subject)
    cfg = run_cfg(subject)
    if restore(seal, [path], cfg):
        print("Verified, skipping", subject, flush=True)
        return
    start = perf_counter()
    rows = list(sequential(subject))
    counts = Counter(r["unit"] for r in rows)
    assert set(counts.values()) == {dict(site=166,epfl=121,fresh=6)[subject]}
    assert len(counts) == dict(site=3,epfl=6,fresh=72)[subject]
    save(path,rows)
    lock(seal,[path],cfg,n=len(rows),seconds=round(perf_counter()-start,3),
         numpy=np.__version__,opencv=cv.__version__)
    print(subject, "frozen",len(rows),"panels",len(counts),"views/blocks",flush=True)


if __name__ == "__main__":
    import sys
    for subject in sys.argv[1:] or ("site","epfl","fresh"):
        run(subject)
