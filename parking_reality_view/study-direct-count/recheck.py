"""Causal enlarged strip recheck. Current and preceding observations must agree."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO, __version__ as ultralytics_version

from prepare import CAMS, TIMES

SETTINGS = {"imgsz":960, "conf":.25, "iou":.60, "classes":[1,2,3,5,7], "quantize":16}
SAME_FRAME_IOU = .35
SAME_FRAME_CONTAINMENT = .70
PREVIOUS_IOU = .50


def overlap(a, b):
    raw = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = float(np.prod(raw))
    area_a, area_b = np.prod(a[2:] - a[:2]), np.prod(b[2:] - b[:2])
    return (intersection / max(1., area_a + area_b - intersection),
            intersection / max(1., min(area_a, area_b)))


def same_frame(a, b):
    joint, contained = overlap(a, b)
    return joint >= SAME_FRAME_IOU or contained >= SAME_FRAME_CONTAINMENT


def infer_strips(model, image):
    width = image.shape[1]
    crop_w = round(width * .55)
    shifts = (0, (width - crop_w) // 2, width - crop_w)
    raw = [image[:, left:left + crop_w].copy() for left in shifts]
    results = model.predict(raw, device=0, verbose=False, **SETTINGS)
    predictions = []
    for left, result in zip(shifts, results, strict=True):
        for box, confidence in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), strict=True):
            if (left > 0 and box[0] < 3) or (left + crop_w < width and box[2] > crop_w - 3):
                continue
            predictions.append((float(confidence), box + np.array([left, 0, left, 0])))
    distinct = []
    for _, box in sorted(predictions, key=lambda item:-item[0]):
        if not any(same_frame(box, kept) for kept in distinct):
            distinct.append(box)
    return distinct


def frame_at(source, tick):
    source.set(cv2.CAP_PROP_POS_FRAMES, tick)
    ok, frame = source.read()
    if not ok or source.get(cv2.CAP_PROP_POS_FRAMES) != tick + 1:
        raise OSError(f"Panel frame unavailable at tick {tick}")
    return frame


def run(panels, archive, weights, outfile):
    model = YOLO(str(weights))
    results = {}
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for cam in CAMS:
        with (archive / f"{cam}.jsonl").open(encoding="utf-8") as data:
            baseline = {}
            for line in data:
                row = json.loads(line)
                if row["frame"] % 20 == 0:
                    baseline[row["frame"]] = [np.array(item["box"]) for item in row["direct"]]
        source = cv2.VideoCapture(str(panels / cam / "cctv.mp4"))
        results[cam] = []
        for t in TIMES:
            tick = t * 2
            previous = infer_strips(model, frame_at(source, tick - 1)) if tick else []
            current = infer_strips(model, frame_at(source, tick))
            boxes = baseline[tick]
            added = []
            for candidate in current:
                if any(same_frame(candidate, anchored) for anchored in boxes):
                    continue
                if any(overlap(candidate, earlier)[0] >= PREVIOUS_IOU for earlier in previous):
                    added.append(candidate)
            results[cam].append({"time_s": t, "base": len(boxes), "added": [x.tolist() for x in added]})
        source.release()
        print(f"{cam} complete ({perf_counter()-start:.1f}s)", flush=True)
    torch.cuda.synchronize()
    with weights.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    payload = {
        "measurements": {"elapsed_seconds":perf_counter() - start,
                         "peak_torch_allocated_mib":torch.cuda.max_memory_allocated() / 2**20,
                         "pytorch":torch.__version__, "ultralytics":ultralytics_version,
                         "gpu":torch.cuda.get_device_name(), "weights_sha256":digest,
                         "settings":SETTINGS, "same_frame_iou":SAME_FRAME_IOU,
                         "same_frame_containment":SAME_FRAME_CONTAINMENT, "previous_iou":PREVIOUS_IOU},
        "rows":results,
    }
    outfile.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panels", "archive", "weights", "outfile"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
