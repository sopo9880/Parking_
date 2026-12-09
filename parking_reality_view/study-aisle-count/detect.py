"""Read original pixels once on the union of the causal 2 and 5 Hz grids."""
import argparse
from bisect import bisect_right
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import cv2 as cv
import numpy as np
import torch

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "study-moving-count"))
from engine import PRIMARY_SHA, SUPPORTED_CLASSES, YOLO, yolo_version
from survey import CAMS, SIZE, projection

END = 1230
GRID = tuple(t for t in range(END * 10 + 1) if t % 2 == 0 or t % 5 == 0)


def source_grid(video):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_packets", "-show_streams",
           "-show_entries", "packet=pts_time:stream=width,height", "-of", "json", str(video)]
    info = json.loads(subprocess.check_output(cmd))
    stamps = sorted(float(x["pts_time"]) for x in info["packets"])
    indices = [bisect_right(stamps, t / 10 + 1e-8) - 1 for t in GRID]
    ages = [t / 10 - stamps[i] for t, i in zip(GRID, indices, strict=True)]
    if min(indices) < 0 or len(set(indices)) != len(GRID) or not 0 <= max(ages) < .04:
        raise ValueError("Incompatible source timestamp grid")
    return info["streams"][0], stamps, indices, max(ages)


def frame_selection(indices):
    spans = []
    previous = {}
    for index in indices:
        key = index % 30
        pos = previous.get(key)
        if pos is not None and spans[pos][1] + 30 == index:
            spans[pos][1] = index
        else:
            previous[key] = len(spans)
            spans.append([index, index])
    return "+".join(f"between(n,{a},{b})*eq(mod(n,30),{a % 30})" for a, b in spans)


def main(video, monitor, weights, out):
    out.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(2)
    with weights.open("rb") as src:
        checksum = hashlib.file_digest(src, "sha256").hexdigest()
    if checksum != PRIMARY_SHA:
        raise ValueError("Wrong checkpoint")
    model = YOLO(str(weights))
    stream, stamps, indices, max_age = source_grid(video)
    w, h = stream["width"], stream["height"]
    transforms = projection(json.loads(monitor.read_bytes())["monitor_grid"]["grid_xy"], w, h)
    script = out / "select.ffscript"
    script.write_text(f"select='{frame_selection(indices)}',hwdownload,format=p010le,showinfo,format=bgr24", encoding="ascii")
    command = ["ffmpeg", "-nostdin", "-v", "info", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
               "-i", str(video), "-an", "-vf", script.read_text(encoding="ascii"), "-fps_mode", "passthrough",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    pixels = np.lib.format.open_memmap(out / "gray.npy", mode="w+", dtype=np.uint8,
                                      shape=(len(GRID), 3, 122, 216))
    data = out / "detections.tmp"
    start = time.perf_counter()
    duration = []
    torch.cuda.reset_peak_memory_stats()
    with (out / "ffmpeg.log").open("wb") as log, data.open("w", encoding="utf-8") as sink:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log) as source:
            try:
                for i, t in enumerate(GRID):
                    raw = source.stdout.read(w * h * 3)
                    if len(raw) != w * h * 3:
                        raise OSError(f"Missing source sample {t / 10}")
                    image = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
                    panels = [cv.warpPerspective(image, matrix, SIZE) for matrix in transforms]
                    for cam, panel in enumerate(panels):
                        pixels[i, cam] = cv.cvtColor(cv.resize(panel, (216, 122), interpolation=cv.INTER_AREA),
                                                    cv.COLOR_BGR2GRAY)
                    tick_started = time.perf_counter()
                    detections = model.predict(panels, device=0, verbose=False, imgsz=960, conf=.25, iou=.60,
                                               classes=list(SUPPORTED_CLASSES), quantize=16)
                    boxes = [result.boxes.data.cpu().numpy()[:, :6].round(3).tolist() for result in detections]
                    duration.append(1000 * (time.perf_counter() - tick_started))
                    sink.write(json.dumps([t, boxes], separators=(",", ":")) + "\n")
                    if i % 500 == 0:
                        print(f"{i}/{len(GRID)} frames; {time.perf_counter() - start:.1f}s", flush=True)
                if source.wait():
                    raise OSError("Original video decoding failed")
            finally:
                if source.poll() is None:
                    source.kill()
    pts = re.findall(r"pts_time:([0-9.eE+-]+)", (out / "ffmpeg.log").read_text(encoding="utf-8", errors="replace"))
    if len(pts) != len(GRID) or any(abs(float(s) - stamps[i]) > .006 for s, i in zip(pts, indices, strict=True)):
        raise ValueError("Monitor presentation sample does not match requested timing")
    pixels.flush()
    os.replace(data, out / "detections.jsonl")
    (out / "capture.json").write_text(json.dumps({
        "frames": len(GRID), "samples_2_fps": END * 2 + 1, "samples_5_fps": END * 5 + 1,
        "max_original_pts_age_s": max_age, "detector_p50_p95_p99_ms": np.percentile(duration,[50,95,99]).tolist(),
        "wall_s": time.perf_counter() - start, "gpu": torch.cuda.get_device_name(),
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "torch": torch.__version__, "ultralytics": yolo_version, "weights_sha256": checksum,
        "imgsz": 960, "batch": 3, "quantize": 16, "confidence": .25, "nms_iou": .60, "camera_keys": CAMS,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "monitor", "weights", "out"):
        p.add_argument(name, type=Path)
    main(**vars(p.parse_args()))
