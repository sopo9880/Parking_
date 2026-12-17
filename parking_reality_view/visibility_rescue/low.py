"""Lower extraction floor for a nested-box diagnostic only. No targets or network."""
from time import perf_counter

from common import HERE, ROOT, STORE, WORK, DETECT, read, save, check, consume, inputs, restore, lock, sha
from fresh import PK, pixel_id, pixels, detector, YOLO_PARAMS, WEIGHTS
from capture import batches

SITE = "9692f5a0b6c2f596495a2d21f9984cadbd8ccc0fbf1d074d632386426cbb6e44"
PUBLIC = "b263fec456b17f1450b4a214d0e9a0f564229e9ea434685f7b66d56405c6c83b"


def feed():
    for row, panels in batches("site"):
        yield "site", row["key"], panels
    for row, panels in batches("public"):
        if row["source"] in {"cnr", "ndis", "epfl"}:
            yield row["source"], row["key"], panels
    for row in read(WORK / "heldback.json"):
        image = pixels(check(PK / row["filename"], row["sha"]).read_bytes())
        assert pixel_id(image) == row["pixel"]
        yield row["source"], row["key"], [image]


def run():
    import torch
    import ultralytics
    torch.set_num_threads(2)
    consume("vr")
    consume("pk")
    check(STORE / "site-seal.json", SITE)
    check(STORE / "public-seal.json", PUBLIC)
    params = dict(YOLO_PARAMS, conf=.05)
    code = inputs(HERE / "SUPPLEMENT_ko.md", HERE / "low.py", HERE / "companion.py", HERE / "fresh.py",
                  HERE / "fusion.py", ROOT / "evidence_bridge/causal.py", DETECT / "capture.py")
    config = dict(code=code, site=SITE, public=PUBLIC, pk=sha(WORK / "pk.seal.json"),
                  vr=sha(WORK / "vr.seal.json"), torch=str(torch.__version__),
                  ultralytics=ultralytics.__version__, params=params)
    for f, h in WEIGHTS.values():
        check(f, h)
    for name, (_, expected) in WEIGHTS.items():
        path = WORK / f"low_{name}.json"
        receipt = WORK / f"low_{name}.seal.json"
        if restore(receipt, [path], config):
            print(name, "already frozen", flush=True)
            continue
        rows, count = {}, 0
        with torch.inference_mode():
            model, spec = detector(name)
            assert expected == spec["sha"]
            start = perf_counter()
            for source, key, panels in feed():
                by_source = rows.setdefault(source, {})
                assert key not in by_source
                by_source[key] = []
                for image in panels:
                    result = model.predict(image, classes=spec["classes"], **params)[0]
                    assert model.predictor.model.fp16 and not model.predictor.model.end2end
                    pred = result.boxes.data.cpu().numpy().astype(float)
                    if source == "epfl":
                        pred = pred[pred[:, 5] == spec["classes"][0]]
                    by_source[key].append(pred)
                    count += 1
                    if not count % 500:
                        print(name, count, flush=True)
            del result, model
        assert count == 166*3 + 1420 + 259 + 726 + 360
        elapsed = perf_counter() - start
        save(path, rows)
        lock(receipt, [path], config, seconds=elapsed, n=count)
        print("Sealed", name, count, round(elapsed, 2), flush=True)


if __name__ == "__main__":
    run()
