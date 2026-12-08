"""Post-validation cumulative image evidence across fixed-camera time windows."""
import argparse
from pathlib import Path

import numpy as np

from collect import LABELS, VIEWS, WINDOWS, write_json
from depth_compare import read_image
from geometry import summarize
from reconstruct import caption, image_write


def run(results, analysis):
    if not (analysis / "validation-summary.json").is_file():
        raise ValueError("Complete held-out validation before pooling time windows.")
    out = analysis / "cumulative"
    out.mkdir(exist_ok=False)
    report = {"coordinate_system": "rectified fixed camera pixels", "scope": "post-validation only",
              "views": {}}
    sources = [(phase, name) for phase, windows in WINDOWS.items() for name, _, _ in windows]
    for view in VIEWS:
        tiles, labels, clean, provenances = [], [], [], []
        for phase, name in sources:
            evidence = results / phase / name / view
            processed = analysis / phase / name / view
            with np.load(evidence / "observations.npz", allow_pickle=False) as obs:
                pixels = summarize({k: obs[k] for k in obs.files})
            clean.append(pixels["visibility"].sum(axis=0))
            labels.append(pixels["structure"])
            tiles.append(read_image(processed / "static-background.png"))
            provenances.append(pixels["background_source_index"])
        observed = np.stack(clean)
        classes = np.stack(labels)
        floor_votes = (classes == LABELS.index("floor")).sum(axis=0)
        known_votes = (classes > 0).sum(axis=0)
        floor = (floor_votes > 0) & (2 * floor_votes > known_votes)
        stable_union = (observed >= 2).any(axis=0)
        any_count = observed.sum(axis=0)
        color_source = np.argmax(observed, axis=0)
        yy, xx = np.indices(color_source.shape)
        mosaic = np.stack(tiles)[color_source, yy, xx]
        mosaic[~stable_union] = (30, 31, 36)
        matched_sample = np.stack(provenances)[color_source, yy, xx]
        destination = out / view
        destination.mkdir()
        image_write(destination / "background.png", mosaic)
        image_write(destination / "floor-mask.png", floor.astype(np.uint8) * 255)
        image_write(destination / "no-clean-sample.png", (any_count == 0).astype(np.uint8) * 255)
        image_write(destination / "comparison.png",
                    np.hstack([caption(mosaic, "Cumulative: visible source samples only"),
                               caption(np.repeat((floor.astype(np.uint8)*255)[..., None], 3, axis=-1),
                                       "Cumulative semantic floor evidence")]))
        np.savez_compressed(destination / "provenance.npz", floor=floor, clean_observations=any_count,
                            source_window_index=np.where(stable_union, color_source, -1),
                            source_sample_index=np.where(stable_union, matched_sample, -1))
        report["views"][view] = {"semantic_floor_fraction": float(floor.mean()),
                                 "background_fraction": float(stable_union.mean()),
                                 "clean_sample_never_seen_fraction": float((any_count == 0).mean()),
                                 "background_unknown_fraction": float((~stable_union).mean()),
                                 "floor_pixels_added_after_first_window": int((floor & (classes[0] != 1)).sum())}
    report["source_windows"] = sources
    write_json(out / "metrics.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("analysis", type=Path)
    args = parser.parse_args()
    run(args.observations, args.analysis)
