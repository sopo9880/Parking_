"""Independent RF crop, reflection, and matched ablation. No score loader."""
import argparse
from collections import Counter
from hashlib import sha256
from time import perf_counter
from op_inputs import (OUT, DOMAINS, SIZES, cases, config, encode, save, read, lock, restore,
                       os, check, sha, np)
from op_core import intervention, project, decision


def evidence(model, rec, image):
    for v in rec["offers"]:
        batch, outer, ok = intervention(image, rec["base"], v)
        obs = model(batch, False)
        assert len(obs) == 4
        back = [project(z, outer, i == 1) for i, z in enumerate(obs)]
        v.update(rect=outer, possible=ok, raw=obs, vote=decision(rec["base"], v, back, ok))
    return rec


def predict(subject, model):
    import torch
    from settings_local import cv, pixel_id
    cfg = config(subject)
    path, seal = OUT / (subject+".json"), OUT / (subject+".seal.json")
    if restore(seal, [path], cfg):
        print(subject, "skip verified", flush=True)
        return
    folder = OUT / "slices" / subject
    version = dict(torch=str(torch.__version__), cv=cv.__version__, device=torch.cuda.get_device_name(),
                   transformers=model.spec["transformers"], numpy=np.__version__)
    work = dict(config=cfg, runtime=version)
    counts = Counter()
    rows, cost = [], []
    start = perf_counter()
    # Each observation is a resumable transaction. Recompute its unlabelled input hash before a skip.
    for j, (r, im) in enumerate(cases(subject)):
        stamp = sha256(encode([r, pixel_id(im), work]).encode()).hexdigest()
        cache = folder / f"{j:05d}.json"
        stampfile = folder / f"{j:05d}.sha.json"
        if stampfile.exists():
            restored = read(check(cache, read(stampfile)["digest"]))
            assert restored["stamp"] == stamp
            rec = restored["panel"]
        else:
            t0 = perf_counter()
            rec = evidence(model, r, im)
            if rec["offers"]:
                cost.append((perf_counter()-t0)*1000/len(rec["offers"]))
                digest = save(cache, dict(stamp=stamp, panel=rec))
                save(stampfile, dict(digest=digest))
        counts.update(o["tag"] for o in rec["offers"])
        rows.append(rec)
        if len(rows) % 200 == 0:
            print(subject, len(rows), "panels;", sum(counts.values()), "offers;",
                  round(perf_counter()-start, 1), "s", flush=True)
    assert len(rows) == SIZES[subject]
    assert len({(r["source"],r["key"],r["index"]) for r in rows}) == len(rows)
    if subject == "site":
        assert counts["H"] == 90
    if subject == "noise":
        assert counts["H"] == 358
    save(path, rows)
    lock(seal, [path], cfg, runtime=version, offers=counts, n=len(rows), seconds=perf_counter()-start,
         p50_p95_ms=np.percentile(cost,[50,95]).round(3) if cost else None,
         newly_timed_panels=len(cost))
    print(subject, len(rows), dict(counts), "sealed", sha(path), flush=True)


def main():
    import torch
    from direct import RFDirect
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="*", default=list(DOMAINS))
    args = parser.parse_args()
    assert set(args.source).issubset(DOMAINS)
    os.environ["YOLO_CONFIG_DIR"] = str(OUT / "settings")
    torch.set_num_threads(2)
    with torch.inference_mode():
        model = RFDirect("C960")
        for s in args.source:
            predict(s, model)


if __name__ == "__main__":
    main()
