"""Run the off-center Perspective Fields comparator on the same panel observations."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2 as cv
import torch

from assess import load, save
from calibrate import load_perspective, read_at
from track import FPS, VIEWS


def run(args):
    start = perf_counter()
    infer = load_perspective(args.weights, args.device)
    estimates = load(args.geocalib / "calibration.json")
    args.output.mkdir(parents=True, exist_ok=False)
    for picture in args.geocalib.glob("*.png"):
        (args.output / picture.name).write_bytes(picture.read_bytes())
    timings = []
    for name, views in estimates["windows"].items():
        for tile in VIEWS:
            cap = cv.VideoCapture(str(args.tracks / f"{tile}-raw.mp4"))
            try:
                for entry in views[tile]:
                    frame = read_at(cap, round(entry["seconds"] * FPS))
                    before = perf_counter()
                    entry["perspective_fields"] = infer(frame)
                    timings.append(perf_counter()-before)
            finally:
                cap.release()
        print(f"Perspective Fields {name} | {perf_counter()-start:.1f}s", flush=True)
    estimates["models"].append("perspective_fields_uncentered")
    estimates["perspective_fields_seconds"] = perf_counter()-start
    estimates["perspective_fields_latency_seconds"] = timings
    if args.device == "cuda":
        estimates["perspective_fields_peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
        estimates["perspective_fields_peak_reserved_mib"] = torch.cuda.max_memory_reserved()/2**20
    save(args.output/"calibration.json",estimates)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("tracks","geocalib","weights","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    torch.set_num_threads(4)
    run(parser.parse_args())
