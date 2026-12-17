"""Repeated static inputs, not additional real-world camera observations. No target loader."""
from collections import Counter
from hashlib import sha256
import os
from time import perf_counter
from vault import (PRIOR, OUT, STORE, MODELS, check, parents, code, read, sha, dump, ready,
                   verify, load, HERE)

import pklot
from settings_local import ROOT as PK, pixel_id, pixels, cv, np, V8, NEW
from capture import files, inventory
from scale_predict import detector
from direct import YOLO_PARAMS

WEIGHTS = {
    "B_NMS": (NEW, "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7"),
    "A": (V8, "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5"),
    "I": (STORE / "training/I/weights.pt", "b4c66de2c89f70e86fc7b3122c0c54d5a3f6817a7fc5a67dadfa1b16217abc63"),
}
SPLIT = "4241f308002866df794504f049c0706bc80745a2171881800cfe1875a48d2e44"
PUBLIC = "b263fec456b17f1450b4a214d0e9a0f564229e9ea434685f7b66d56405c6c83b"
N_FRAMES = 21


def rank(source, uid):
    return sha256(f"CM01/{source}/{uid}".encode()).digest()


def choose():
    check(files("public")[-1], PUBLIC)
    check(pklot.SPLIT_LOCK, SPLIT)
    cfg = dict(code=code("perturb.py"), parents=parents("vr", "probe", "pk"), split=SPLIT, public=PUBLIC)
    if ready("selection", cfg):
        return load("selection")
    nested = read(PRIOR / "nested.json")
    observations = read(PRIOR / "static.json")
    index = {(z["source"], z["key"]): z for z in inventory("public")}
    chosen = []
    for domain in ("cnr", "ndis"):
        pool = {True:[], False:[]}
        for r in observations:
            if r["source"] == domain:
                pool[len(nested[domain][r["key"]]["N"][0]) > len(r["arms"]["S"])].append(r["key"])
        for flag, ids in pool.items():
            for key in sorted(ids, key=lambda k:rank(domain, k))[:len(pool[True])]:
                row = index[domain, key]
                chosen.append(dict(source=domain, key=key, pixel=row["pixel"], offset=row["offset"],
                                   length=row["length"], sha=row["sha"], group="case" if flag else "control"))
    assert len(chosen) == 60
    # Use only metadata and hashes for the original partition, never targets in the predictor.
    prior = pklot.load()[0] + read(PRIOR / "heldback.json")
    assert len(prior) == 1512
    seen = {key:{e[key] for e in prior} for key in ("key","filename","sha","pixel")}
    for name in pklot.PK_SOURCES:
        day = max((r["day"] for r in prior if r["source"] == name and r.get("split") == "train"), default="")
        ids = [m for m in pklot.metadata(name) if pklot.day(m) > day]
        count = 0
        for m in sorted(ids, key=lambda r:rank(name, r["id"])):
            k, f = str(m["id"]), m["file_name"]
            if k in seen["key"] or f in seen["filename"]:
                continue
            src = (PK / f).read_bytes()
            row = dict(source=name, key=k, filename=f, day=pklot.day(m), group="fresh",
                       sha=sha256(src).hexdigest(), pixel=pixel_id(pixels(src)))
            if any(row[key] in seen[key] for key in seen):
                continue
            for key in seen:
                seen[key].add(row[key])
            chosen.append(row)
            count += 1
            if count == 24:
                break
        assert count == 24
    assert len(chosen) == 132
    dump("selection", cfg, chosen, groups=Counter(e["group"] for e in chosen))
    return chosen


def iterate():
    # t=0 reproduces the original single-image path. Later observations keep geometry fixed.
    gamma = (.88,1.06,1.,.94,1.12)
    quality = (82,58,93,70)
    for i in range(20):
        yield gamma[i % 5], quality[i % 4]


def variants(image):
    yield image
    for gamma, quality in iterate():
        lut = np.clip(255 * (np.arange(256) / 255) ** gamma, 0, 255).astype(np.uint8)
        ok, buf = cv.imencode(".jpg", cv.LUT(image,lut), [cv.IMWRITE_JPEG_QUALITY,quality])
        assert ok
        yield pixels(buf)


def pictures(selection):
    with files("public")[0].open("rb") as f:
        for row in selection:
            if row["group"] == "fresh":
                raw = (PK / row["filename"]).read_bytes()
            else:
                f.seek(row["offset"])
                raw = f.read(row["length"])
            assert sha256(raw).hexdigest() == row["sha"]
            image = pixels(raw)
            assert pixel_id(image) == row["pixel"]
            yield image


def run():
    import torch
    import ultralytics
    os.environ["YOLO_CONFIG_DIR"] = str(OUT / "settings")
    torch.set_num_threads(2)
    choice = choose()
    print("Selected only from hashes and observation metadata:", len(choice), flush=True)
    for path, s in WEIGHTS.values():
        check(path,s)
    check(STORE / "training/I/result.json","caea9915a714f02c45f1bc8504de47c093accee842327f562173d21d929b7714")
    cfg = dict(code=code("perturb.py"), selection=sha(OUT/"selection.seal.json"),
               weights={k:s for k,(_,s) in WEIGHTS.items()}, params=YOLO_PARAMS,
               torch=str(torch.__version__),ultralytics=ultralytics.__version__,cv=cv.__version__)
    for name in MODELS:
        label = "noise_"+name
        if ready(label,cfg):
            print(label,"verified without new inference",flush=True)
            continue
        results = []
        imgs = sha256()
        start = perf_counter()
        with torch.inference_mode():
            model, spec = detector(name)
            assert spec["sha"] == WEIGHTS[name][1]
            for _ in range(4):
                model.predict(np.zeros((720,1280,3),np.uint8), classes=spec["classes"],**YOLO_PARAMS)
            for k, image in enumerate(pictures(choice)):
                batch = []
                for v in variants(image):
                    imgs.update(pixel_id(v).encode())
                    out = model.predict(v,classes=spec["classes"],**YOLO_PARAMS)[0]
                    assert model.predictor.model.fp16 and not model.predictor.model.end2end
                    batch.append(out.boxes.data.cpu().numpy().astype(float))
                assert len(batch) == N_FRAMES
                results.append(batch)
                if not (k+1)%30:
                    print(name,k+1,flush=True)
            del model,out
        elapsed = round(perf_counter()-start,3)
        assert len(results) == 132
        dump(label,cfg,results,n=N_FRAMES*len(results),seconds=elapsed,pixels=imgs.hexdigest())
        print(label,"sealed",elapsed,flush=True)
    assert len({verify("noise_"+n)["pixels"] for n in MODELS}) == 1


if __name__ == "__main__":
    run()
