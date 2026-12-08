"""Collect local, per-frame observations for single-camera reconstruction."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

from depth_compare import load_da3, load_v2
from reconstruct import TILE_NAMES, detect_grid, image_write, progress, sample_video, warp_tiles

SEG = "nvidia/segformer-b2-finetuned-ade-512-512"
SEG_REV = "de01bae28967510f9ddd496c60a969357195400c"
WINDOWS = {"dev": (("dev1", 0, 295), ("dev2", 300, 590)),
           "validation": (("val1", 650, 915), ("val2", 940, 1229))}
VIEWS = tuple(t for t in TILE_NAMES if t != "top_right")
# Order matters in the persisted label raster. Zero is UNKNOWN.
LABELS = ("UNKNOWN", "floor", "wall", "column", "ceiling", "vehicle", "person")
SEM_NAMES = {
    "floor": {"floor", "road", "path"},
    "wall": {"wall"},
    "column": {"column", "pillar"},
    "ceiling": {"ceiling"},
    "vehicle": {"car", "truck", "bus", "van", "motorcycle", "minibike", "bicycle"},
    "person": {"person"},
}
VEHICLE_IDS = [1, 2, 3, 5, 7]  # COCO bicycle, car, motorcycle, bus, truck


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def seg_model(device):
    processor = AutoImageProcessor.from_pretrained(SEG, revision=SEG_REV, local_files_only=True,
                                                   use_fast=False)
    model = SegformerForSemanticSegmentation.from_pretrained(
        SEG, revision=SEG_REV, local_files_only=True).to(device).eval()
    names = {int(i): name.casefold() for i, name in model.config.id2label.items()}
    sets = [[i for i, n in names.items() if set(n.split("; ")) & SEM_NAMES[key]]
            for key in LABELS[1:]]
    if any(not group for group in sets):
        raise ValueError(f"Semantic class map is incomplete: {sets}")

    @torch.inference_mode()
    def segment(rgb):
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        logits = model(**inputs).logits
        native = torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear",
                                                 align_corners=False)[0].softmax(0)
        maximum, top = native.max(0)
        semantic = torch.zeros_like(top, dtype=torch.uint8)
        for index, group in enumerate(sets, start=1):
            match = torch.isin(top, torch.tensor(group, device=device))
            semantic[match & (maximum >= .32)] = index
        floor_probability = native[sets[0]].sum(0)
        return semantic.cpu().numpy(), floor_probability.cpu().numpy()

    return segment


def vehicle_masks(result, shape):
    if result.masks is None:
        return np.empty((0, 4), np.float32), np.empty((0, *shape), bool)
    boxes = result.boxes.xyxy.cpu().numpy()
    masks = result.masks.data.cpu().numpy()
    masks = np.stack([cv.resize(m, shape[::-1], interpolation=cv.INTER_NEAREST) > .5
                      for m in masks])
    return boxes, masks


def vehicle_motion(first, later, shape):
    # Match only short adjacent observations. Unmatched objects retain UNKNOWN motion.
    a, masks = vehicle_masks(first, shape)
    b, _ = vehicle_masks(later, shape)
    motion = np.zeros(shape, np.uint8)
    if not len(a):
        return motion
    motion[masks.any(axis=0)] = 3
    if not len(b):
        return motion
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersect = np.prod(np.maximum(hi - lo, 0), axis=2)
    union = np.prod(a[:, 2:] - a[:, :2], axis=1)[:, None] + np.prod(b[:, 2:] - b[:, :2], axis=1)
    iou = intersect / np.maximum(union - intersect, 1)
    rows, cols = linear_sum_assignment(iou, maximize=True)
    for i, j in zip(rows, cols):
        if iou[i, j] >= .3:
            shift = np.linalg.norm((a[i, :2] + a[i, 2:] - b[j, :2] - b[j, 2:]) / 2)
            limit = max(2.5, .075 * np.linalg.norm(a[i, 2:] - a[i, :2]))
            motion[masks[i]] = 1 if shift < limit else 2
    return motion


def sample_window(video, start, stop, count):
    frames, meta = sample_video(video, count, start, stop - 1)
    fits = [detect_grid(frame) for frame in frames]
    good = [fit[0] for fit in fits if fit is not None]
    if len(good) < len(frames) * .65:
        raise ValueError("Insufficient monitor evidence in this time window.")
    grid = np.median(good, axis=0)
    accepted = [(i, frame) for i, frame in enumerate(frames)
                if fits[i] is not None and np.linalg.norm(fits[i][0] - grid, axis=-1).max() <= 12]
    if len(accepted) < 6:
        raise ValueError("Too few frames agree with the window's monitor grid.")
    cap = cv.VideoCapture(str(video))
    pairs = []
    measured_times = []
    try:
        for i, frame in accepted:
            t = meta["decoded_seconds"][i]
            cap.set(cv.CAP_PROP_POS_FRAMES, round((t + .6) * meta["fps"]))
            ok, later = cap.read()
            if ok:
                later = cv.resize(later, frame.shape[1::-1], interpolation=cv.INTER_AREA)
                pairs.append((warp_tiles(frame, grid), warp_tiles(later, grid)))
                measured_times.append(t)
    finally:
        cap.release()
    if len(pairs) < 6:
        raise ValueError("Too few complete video pairs to analyze.")
    return pairs, measured_times, grid


def collect(args):
    from ultralytics import YOLO

    started = perf_counter()
    out = args.output / args.phase
    out.mkdir(parents=True, exist_ok=False)
    cv.setNumThreads(4)
    torch.set_num_threads(4)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Explicitly select --device cpu to use CPU.")
        torch.cuda.reset_peak_memory_stats()
    t = perf_counter()
    models = {
        "v2": load_v2(args.device)[0],
        "da3": load_da3()[0],
        "segformer": seg_model(args.device),
        "yolo": YOLO(str(args.vehicles), task="segment"),
    }
    info = {"phase": args.phase, "samples_requested_per_window": args.samples,
            "video_sha256": sha256(args.video), "labels": LABELS,
            "segformer_revision": SEG_REV, "vehicle_weights_sha256": sha256(args.vehicles),
            "torch": torch.__version__, "opencv": cv.__version__, "device": args.device,
            "da3_device": "CPUExecutionProvider", "pair_offset_seconds": .6,
            "setup_seconds_including_video_hash": perf_counter() - t, "windows": {}}
    started_work = perf_counter()
    done = 0
    intended = 2 * len(VIEWS)
    for name, start, stop in WINDOWS[args.phase]:
        pairs, timestamps, grid = sample_window(args.video, start, stop, args.samples)
        window = {"window_seconds": [start, stop], "timestamps": timestamps,
                  "monitor_grid_xy": grid.tolist(), "views": {}}
        info["windows"][name] = window
        for tile in VIEWS:
            stage = perf_counter()
            path = out / name / tile
            path.mkdir(parents=True)
            ix = TILE_NAMES.index(tile)
            initial = [first[ix] for first, _ in pairs]
            alternate = [later[ix] for _, later in pairs]
            timings = {key: [] for key in models}
            observations = {"rgb": [], "semantic": [], "floor_prob": [], "vehicle_motion": [],
                            "near_v2": [], "near_da3": []}
            for first, later in zip(initial, alternate):
                rgb = cv.cvtColor(first, cv.COLOR_BGR2RGB)
                j = perf_counter()
                semantic, probabilities = models["segformer"](rgb)
                timings["segformer"].append(perf_counter() - j)
                j = perf_counter()
                results = models["yolo"].predict([first, later], device=args.device, imgsz=640,
                                                 conf=.22, classes=VEHICLE_IDS,
                                                 retina_masks=True, verbose=False)
                motion = vehicle_motion(*results, first.shape[:2])
                timings["yolo"].append(perf_counter() - j)
                semantic[motion > 0] = LABELS.index("vehicle")
                # Include semantic-only detections in the masked foreground.
                motion[(semantic == LABELS.index("vehicle")) & (motion == 0)] = 3
                j = perf_counter()
                v2 = models["v2"](rgb)
                timings["v2"].append(perf_counter() - j)
                j = perf_counter()
                depth = models["da3"](rgb)
                inverse = np.full(depth.shape, np.nan, np.float32)
                np.divide(1., depth, out=inverse, where=np.isfinite(depth) & (depth > 0))
                timings["da3"].append(perf_counter() - j)
                for key, item in zip(observations, (first, semantic, probabilities.astype(np.float16),
                                                   motion, v2, inverse)):
                    observations[key].append(item)
            image_write(path / "raw.png", initial[len(initial) // 2])
            np.savez_compressed(path / "observations.npz", **observations)
            window["views"][tile] = {"seconds": perf_counter() - stage,
                                     "model_latency_ms": {k: [float(t * 1000) for t in v]
                                                          for k, v in timings.items()}}
            done += 1
            estimate = (perf_counter() - started_work) / done * (intended - done)
            progress(f"{args.phase} | {name} | {tile} | {done}/{intended}", started, stage, estimate)
    if args.device == "cuda":
        info["gpu"] = {"name": torch.cuda.get_device_name(), "torch_cuda": torch.version.cuda,
                       "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                       "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}
    info["elapsed_seconds"] = perf_counter() - started
    write_json(out / "collection.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("vehicles", type=Path, help="Local COCO YOLOv8n-seg weights")
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase", required=True, choices=WINDOWS)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    if args.samples < 6:
        parser.error("Use six or more paired observation times per window.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["YOLO_OFFLINE"] = "true"
    if not args.vehicles.is_file():
        parser.error("Pass an existing local vehicle-weights file.")
    collect(args)
