"""Render a local side-by-side replay of a previously estimated monitor grid."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from reconstruct import TILE_NAMES, caption, warp_tiles


def render(video, metrics, output, start, seconds):
    measure = json.loads(metrics.read_text(encoding="utf-8"))
    grid_info = measure["monitor_grid"]
    if grid_info["status"] != "RECTIFIED_GRID_CANDIDATE":
        raise ValueError("No rectified grid candidate is available.")
    grid = np.array(grid_info["grid_xy"])
    width, height = grid_info["processing_width"], grid_info["processing_height"]
    active = [measure["tiles"][name]["status"] == "ACTIVE_VIEW_CANDIDATE" for name in TILE_NAMES]
    cap = cv.VideoCapture(str(video))
    writer = None
    written = 0
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if not cap.isOpened() or fps <= 0 or int(cap.get(cv.CAP_PROP_FRAME_COUNT)) != measure["source"]["frame_count"]:
            raise ValueError("Use the original input video for this geometry report.")
        source_skip = max(1, round(fps / 10))
        start_frame = round(start * fps)
        cap.set(cv.CAP_PROP_POS_FRAMES, start_frame)
        n = round(seconds * fps)
        for i in range(n):
            if i % source_skip:
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv.resize(frame, (width, height), interpolation=cv.INTER_AREA)
            panels = warp_tiles(frame, grid)
            timestamp = (start_frame + i) / fps
            raw = caption(cv.resize(frame, (480, 270)), f"Original monitor | {timestamp:.1f}s")
            cells = [raw]
            for name, panel, seen in zip(TILE_NAMES, panels, active):
                if seen:
                    cells.append(caption(panel, name.replace("_", " ") + " | rectified CCTV"))
            while len(cells) < 4 or len(cells) % 2:
                cells.append(caption(np.full_like(panels[0], 25), "UNKNOWN"))
            canvas = np.vstack([np.hstack(cells[i:i + 2]) for i in range(0, len(cells), 2)])
            if writer is None:
                writer = cv.VideoWriter(str(output), cv.VideoWriter_fourcc(*"mp4v"),
                                        fps / source_skip, (canvas.shape[1], canvas.shape[0]))
                if not writer.isOpened():
                    raise OSError("Could not open the output MP4.")
            writer.write(canvas)
            written += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if not written:
        raise ValueError("No frames were decoded for the requested window.")
    print(f"Wrote {written} sampled frames to {output.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float, default=20)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".mp4" or args.output.exists():
        parser.error("Specify a new MP4 path.")
    if not np.isfinite([args.start, args.seconds]).all() or args.start < 0 or args.seconds <= 0:
        parser.error("Specify finite times with nonnegative start and positive duration.")
    render(args.video, args.metrics, args.output, args.start, args.seconds)
