"""Additional car-only EPFL frames 1..121; no annotations or evaluation imports."""
from localio import (TEMP, WORK, PUBLIC, WEIGHT_SHA, EPFL_SHA, check, fingerprint, save, lock,
                     restore, np, sha)
from time import perf_counter
from hashlib import sha256
from zipfile import ZipFile

RAW = WORK / "early-private.json"
SEAL = WORK / "early-seal.json"
OPTIONS = dict(imgsz=960, conf=.25, iou=.60, device=0, quantize=16, batch=1, verbose=False,
               save=False, classes=[2, 3, 5, 7])


def config():
    return dict(images=EPFL_SHA, model=WEIGHT_SHA, args=OPTIONS, end2end=False,
                code=fingerprint("early.py", "localio.py", "PROTOCOL_ko.md"))


def run():
    if restore(SEAL, [RAW], config()):
        print("Early split verified, no detector calls")
        return
    model_file = check(TEMP.parent / "weights/yolo26m.pt", WEIGHT_SHA)
    dataset = check(PUBLIC / "epfl-images.zip", EPFL_SHA)
    WORK.mkdir(parents=True, exist_ok=True)
    import cv2
    import torch
    import ultralytics
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = ultralytics.YOLO(str(model_file))
    assert model.names[2] == "car" and model.model.model[-1].cv2 is not None
    model.model.end2end = False
    records, elapsed = [], []
    digest = sha256()
    with torch.inference_mode(), ZipFile(dataset) as z:
        for _ in range(4):
            model.predict(np.zeros((288, 360, 3), np.uint8), **OPTIONS)
        assert model.predictor.model.fp16 and not model.predictor.model.end2end
        assert model.predictor.args.nms is None
        torch.cuda.synchronize()
        for cam in range(6):
            for idx in range(1, 122):
                raw = z.read(f"c{cam}/{idx:08}.jpg")
                im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                assert im.shape == (288, 360, 3)
                digest.update(sha256(im).digest())
                start = perf_counter()
                det = model.predict(im, **OPTIONS)[0].boxes.data.cpu().numpy().astype(float)
                torch.cuda.synchronize()
                elapsed.append(1000 * (perf_counter() - start))
                rows = det[det[:, 5] == 2.]
                assert np.isfinite(rows).all() and (rows[:, 4] >= .25).all()
                records.append(dict(scene=str(cam), key=f"{cam}/{idx}", t=idx, grid=idx, S=[rows]))
            print("Early EPFL", cam + 1, "/ 6 streams", flush=True)
    assert len(records) == 726
    save(RAW, records)
    versions = dict(torch=str(torch.__version__), ultralytics=ultralytics.__version__, cv=cv2.__version__)
    print("Early sealed", lock(SEAL, [RAW], config(), n=len(records), versions=versions,
                               pixels=digest.hexdigest(), timing_ms=np.percentile(elapsed, [50, 95])))
    assert restore(SEAL, [RAW], config())


if __name__ == "__main__":
    run()
