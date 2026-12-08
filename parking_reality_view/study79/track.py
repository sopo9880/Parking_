"""Sample the original monitor capture and collect local segmentation/track observations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from reconstruct import PANEL_SIZE, TILE_NAMES, warp_tiles

VIEWS = ("top_left", "bottom_left", "bottom_right")
PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_bytes())
FPS = PROTOCOL["sample_fps"]
SIZE = (960, 540)


def video_frames(path, stop, decoder):
    filters = (["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] if decoder == "cuda" else [])
    source = ("scale_cuda=960:540,hwdownload,format=p010le" if decoder == "cuda" else
              "scale=960:540")
    args = ["ffmpeg", "-nostdin", "-v", "error", *filters, "-i", str(path),
            "-t", str(stop), "-map", "0:v:0", "-an", "-sn", "-dn",
            "-vf", f"{source},fps={FPS}:start_time=0,format=bgr24",
            "-threads", "2", "-f", "rawvideo", "pipe:1"]
    nbytes = SIZE[0] * SIZE[1] * 3
    with subprocess.Popen(args, stdout=subprocess.PIPE) as process:
        try:
            while raw := process.stdout.read(nbytes):
                if len(raw) != nbytes:
                    raise OSError("FFmpeg returned an incomplete raw video frame")
                yield np.frombuffer(raw, np.uint8).reshape(SIZE[1], SIZE[0], 3)
            if process.wait():
                raise OSError(f"FFmpeg {decoder} decode failed")
        finally:
            if process.poll() is None:
                process.kill()


def contact_proxy(mask, box, shape):
    x1, y1, x2, y2 = box
    height, width = shape
    if mask is None or x1 < 4 or y1 < 3 or x2 >= width - 4 or y2 >= height - 4:
        return None
    rows, cols = np.nonzero(mask)
    if len(rows) < 40:
        return None
    low = rows >= np.quantile(rows, .90)
    if low.sum() < 6 or np.ptp(cols[low]) < 3:
        return None
    # Visible lower silhouette, not a detector-box center or measured tire contact.
    return [round(float(np.median(cols[low])), 2), round(float(np.quantile(rows[low], .8)), 2)]


def collect(args):
    from ultralytics import YOLO
    from ultralytics.trackers.byte_tracker import BYTETracker

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    cv.setNumThreads(3)
    torch.set_num_threads(4)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    conf = PROTOCOL["track"]["confidence"]
    detector = YOLO(str(args.weights), task="segment")
    prior = json.loads(args.monitor.read_bytes())
    grid = np.array(prior["monitor_grid"]["grid_xy"])
    ix = [TILE_NAMES.index(view) for view in VIEWS]
    config = SimpleNamespace(track_high_thresh=.34, track_low_thresh=conf, new_track_thresh=.34,
                             track_buffer=4, match_thresh=.80, fuse_score=True)
    trackers = [BYTETracker(config) for _ in VIEWS]
    writers = [cv.VideoWriter(str(out / f"{view}-raw.mp4"), cv.VideoWriter_fourcc(*"mp4v"),
                             FPS, PANEL_SIZE) for view in VIEWS]
    num_frames = 0
    timing = []
    counts = {v: 0 for v in VIEWS}
    segments = []

    def process(batch, handle):
        nonlocal num_frames
        t = perf_counter()
        predictions = detector.predict(batch, device=args.device, imgsz=480, conf=conf, iou=.60,
                                       classes=[1, 2, 3, 5, 7], retina_masks=True, verbose=False,
                                       half=args.device == "cuda", batch=len(batch))
        for j, (panel, result) in enumerate(zip(batch, predictions)):
            k = j % len(ix)
            writers[k].write(panel)
            boxes = result.boxes.cpu().numpy()
            tracked = trackers[k].update(boxes, panel)
            masks = (result.masks.data.cpu().numpy() > .5) if result.masks is not None else []
            for row in tracked:
                det = int(row[-1])
                if det >= len(boxes):
                    continue
                box = boxes.xyxy[det].astype(float).tolist()
                contact = contact_proxy(masks[det] if det < len(masks) else None, box, panel.shape[:2])
                record = {"tile": VIEWS[k], "frame": num_frames + j // len(ix), "id": int(row[4]),
                          "box": [round(x, 2) for x in box], "contact": contact,
                          "confidence": round(float(boxes.conf[det]), 4), "class": int(boxes.cls[det]),
                          "provenance": "sampled_detection"}
                handle.write(json.dumps(record, separators=(",", ":")) + "\n")
                counts[VIEWS[k]] += 1
        num_frames += len(batch) // len(ix)
        timing.append(perf_counter() - t)

    try:
        if not all(writer.isOpened() for writer in writers):
            raise OSError("Could not open per-camera video writers")
        with (out / "observations.jsonl").open("w", encoding="utf-8") as handle:
            for frame in video_frames(args.video, args.stop, args.decoder):
                panels = warp_tiles(frame, grid)
                segments.extend(panels[i] for i in ix)
                if len(segments) < len(ix) * 10:
                    continue
                process(segments, handle)
                segments.clear()
                if num_frames % 100 == 0:
                    elapsed = perf_counter() - started
                    eta = max(args.stop * FPS - num_frames, 0) * elapsed / num_frames
                    print(f"Tracks: {num_frames}/{round(args.stop*FPS)} frames | elapsed {elapsed:.1f}s | ETA {eta:.1f}s",
                          flush=True)
            if segments:
                process(segments, handle)
    finally:
        for writer in writers:
            writer.release()
    if num_frames < int(args.stop * FPS) - 1:
        raise RuntimeError(f"Unexpectedly short decode: {num_frames} frames")
    result = {"sample_fps": FPS, "sampled_frames": num_frames, "seconds": perf_counter() - started,
              "batch_processing_ms_p50_p95_p99": (np.quantile(timing, [.5, .95, .99])*1000).tolist(),
              "track_observations": counts, "decoder": args.decoder,
              "sample_timeline": "FFmpeg fps resampling, output frame index / sample fps",
              "tracker": "Ultralytics ByteTrack, one instance per panel", "device": args.device}
    if args.device == "cuda":
        result.update(gpu=torch.cuda.get_device_name(), peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    (out / "tracking.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "monitor", "weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--stop", type=float, default=1230.5)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--decoder", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Provide an existing local YOLO segmentation checkpoint.")
    os.environ["YOLO_OFFLINE"] = "true"
    collect(args)
