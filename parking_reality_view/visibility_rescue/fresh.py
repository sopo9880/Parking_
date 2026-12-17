"""VR01 held-back PKLot images; never parse their car instances in this step."""
import hashlib
import os
from time import perf_counter

from common import WORK, HERE, ROOT, DETECT, STORE, check, sha, read, save, restore, lock, inputs
from fusion import static
import pklot
from settings_local import ROOT as PK, pixel_id, pixels, NEW, V8
(WORK / "settings").mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(WORK / "settings")
from scale_predict import detector
from direct import YOLO_PARAMS
PK_LOCK = "4241f308002866df794504f049c0706bc80745a2171881800cfe1875a48d2e44"
I_LOCK = "caea9915a714f02c45f1bc8504de47c093accee842327f562173d21d929b7714"
WEIGHTS = {"B_NMS": (NEW, "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7"),
           "A": (V8, "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5"),
           "I": (STORE / "training/I/weights.pt", "b4c66de2c89f70e86fc7b3122c0c54d5a3f6817a7fc5a67dadfa1b16217abc63")}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def select():
    check(pklot.SPLIT_LOCK, PK_LOCK)
    prior, _ = pklot.load()
    assert len(prior) == 1152
    fields = ("key", "filename", "sha", "pixel")
    seen = {k: {r[k] for r in prior} for k in fields}
    chosen, stats = [], {}
    for camera in pklot.PK_SOURCES:
        cutoff = max((r["day"] for r in prior if r["source"] == camera and r["split"] == "train"),
                     default="")
        assert bool(cutoff) == (camera != "ufpr05")
        ranked = sorted((r for r in pklot.metadata(camera) if pklot.day(r) > cutoff),
                        key=lambda r: digest(f'VR01/{camera}/{r["id"]}'.encode()))
        count, skipped, days = 0, 0, set()
        for row in ranked:
            k, f = str(row["id"]), row["file_name"]
            if k in seen["key"] or f in seen["filename"]:
                skipped += 1
                continue
            raw = (PK / f).read_bytes()
            im = pixels(raw)
            assert im.shape == (720, 1280, 3)
            item = dict(source=camera, key=k, day=pklot.day(row), filename=f,
                        sha=digest(raw), pixel=pixel_id(im))
            if any(item[key] in seen[key] for key in fields):
                skipped += 1
                continue
            for key in fields:
                seen[key].add(item[key])
            chosen.append(item)
            days.add(item["day"])
            count += 1
            if count == 120:
                break
        assert count == 120
        stats[camera] = dict(eligible_before_exclusion=len(ranked), skipped=skipped, selected=count,
                             dates=len(days), later_than_training=bool(cutoff))
    return chosen, stats


def run():
    import torch
    import ultralytics
    torch.set_num_threads(2)
    check(STORE / "training/I/result.json", I_LOCK)
    for f, h in WEIGHTS.values():
        check(f, h)
    rows, stats = select()
    print("Held back:", stats, flush=True)
    code = inputs(HERE / "fresh.py", HERE / "fusion.py", ROOT / "evidence_bridge/causal.py",
                  *(DETECT / k for k in ("pklot.py", "settings_local.py", "scale_predict.py", "direct.py")))
    config = dict(code=code, selection=save(WORK / "heldback.json", rows),
                  lock=PK_LOCK, weights={k: v[1] for k, v in WEIGHTS.items()},
                  python_torch=str(torch.__version__), ultralytics=ultralytics.__version__,
                  gpu=torch.cuda.get_device_name(0), params=YOLO_PARAMS)
    pred, seal = WORK / "pk.json", WORK / "pk.seal.json"
    if restore(seal, [pred], config):
        print("Predictions verified: no GPU rerun")
        return
    # Store each source independently to avoid repeated inference on interruption.
    raw, timings = {}, {}
    for name, (_, expected) in WEIGHTS.items():
        file, receipt = WORK / (name + ".json"), WORK / (name + ".seal.json")
        if not restore(receipt, [file], config):
            out = []
            with torch.inference_mode():
                model, spec = detector(name)
                assert spec["sha"] == expected
                start = perf_counter()
                for row in rows:
                    img = pixels(check(PK / row["filename"], row["sha"]).read_bytes())
                    assert pixel_id(img) == row["pixel"]
                    result = model.predict(img, classes=spec["classes"], **YOLO_PARAMS)[0]
                    assert model.predictor.model.fp16 and not model.predictor.model.end2end
                    out.append(result.boxes.data.cpu().numpy().astype(float))
                elapsed = perf_counter() - start
                del result, model
            save(file, out)
            lock(receipt, [file], config, seconds=elapsed, n=len(out))
        raw[name] = read(file)
        timings[name] = round(read(receipt)["seconds"], 2)
        print("Verified:", name, len(raw[name]), timings[name], flush=True)
    ready = [dict(source=r["source"], key=r["key"], arms=static(*obs))
             for r, *obs in zip(rows, *raw.values(), strict=True)]
    assert len(ready) == 360
    save(pred, ready)
    lock(seal, [pred, WORK / "heldback.json"], config, selection=stats, seconds=timings)
    print("3 x 120 sealed before reading test instances", flush=True)


if __name__ == "__main__":
    run()
