"""Re-check Study 77 video evidence and overlay the rejected monitor grid."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from depth_compare import read_image
from reconstruct import detect_grid, image_write, panel_quads


def prefix(gray):
    return {"p10_p50_p90_luma": np.quantile(gray, [.1, .5, .9]).tolist(),
            "low_luma_lt38": float((gray < 38).mean()),
            "clipped_luma_ge248": float((gray >= 248).mean()),
            "laplacian_variance": float(cv.Laplacian(gray, cv.CV_64F).var())}


def run(video, previous, depth, output):
    output.mkdir(parents=True, exist_ok=False)
    prior = json.loads((previous / "metrics.json").read_bytes())
    old_depth = json.loads((depth / "depth-metrics.json").read_bytes())
    monitor = prior["monitor_grid"]
    source = prior["source"]
    reference = np.float32(monitor["grid_xy"])
    cap = cv.VideoCapture(str(video))
    excluded = []
    try:
        for index, seconds in enumerate(source["decoded_seconds"]):
            if index in monitor["used_frame_indices"]:
                continue
            cap.set(cv.CAP_PROP_POS_FRAMES, round(seconds * source["fps"]))
            ok, frame = cap.read()
            if not ok:
                excluded.append({"index": index, "seconds": seconds, "status": "decode_failed"})
                continue
            scaled = cv.resize(frame, (monitor["processing_width"], monitor["processing_height"]),
                               interpolation=cv.INTER_AREA)
            candidate = detect_grid(scaled)
            detail = {"index": index, "seconds": seconds,
                      "recorded_max_grid_displacement_px": monitor["individual_max_deviation_px"][index],
                      "acceptance_threshold_px": .025 * monitor["processing_height"]}
            if candidate:
                grid = candidate[0]
                detail["xy_displacement_px"] = (grid - reference).tolist()
                for points, color in ((reference, (72, 223, 155)), (grid, (73, 142, 247))):
                    for quad in panel_quads(points):
                        cv.polylines(scaled, [quad.round().astype(np.int32)], True, color, 2, cv.LINE_AA)
                cv.rectangle(scaled, (125, 132), (575, 180), (25, 28, 31), -1)
                cv.putText(scaled, "Green: consensus | Orange: excluded fit", (136, 160),
                           cv.FONT_HERSHEY_SIMPLEX, .61, (244, 246, 252), 1, cv.LINE_AA)
                image_write(output / f"excluded-{index}.png", scaled)
            excluded.append(detail)
    finally:
        cap.release()
    views = {}
    for tile, model_scores in old_depth["tiles"].items():
        image = read_image(previous / tile / "appearance.png", cv.IMREAD_GRAYSCALE)
        views[tile] = {**prefix(image), "v2_da3_rank_spearman": model_scores["cross_model_rank_agreement"],
                      "study77_static_fraction": prior["tiles"][tile]["stable_appearance_fraction"]}
    result = {"excluded_decoded_samples": excluded, "views": views}
    (output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "geometry77", "depth77", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.video, args.geometry77, args.depth77, args.output)
