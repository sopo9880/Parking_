"""Compare completed grid predictions with operator panel ROIs after inference."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from reconstruct import TILE_NAMES, panel_quads


def polygon_iou(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)
    if not (cv.isContourConvex(a) and cv.isContourConvex(b)):
        raise ValueError("Each ROI must be a convex quadrilateral in perimeter order.")
    shared, _ = cv.intersectConvexConvex(a, b)
    return float(shared / (cv.contourArea(a) + cv.contourArea(b) - shared))


def evaluate(metrics_path, reference_path, reference_size):
    metrics_bytes, reference_bytes = metrics_path.read_bytes(), reference_path.read_bytes()
    metrics = json.loads(metrics_bytes)
    grid = metrics["monitor_grid"]
    if grid["status"] != "RECTIFIED_GRID_CANDIDATE":
        raise ValueError("No rectified grid candidate is available.")
    scale = np.array(reference_size) / [grid["processing_width"], grid["processing_height"]]
    active = [(name, quad * scale)
              for name, quad in zip(TILE_NAMES, panel_quads(np.array(grid["grid_xy"])))
              if metrics["tiles"][name]["status"] == "ACTIVE_VIEW_CANDIDATE"]
    references = json.loads(reference_bytes.decode("utf-8-sig"))
    polygons = [(name, np.asarray(roi["points"], dtype=float)) for name, roi in references.items()]
    if any(points.shape != (4, 2) or not np.isfinite(points).all() for _, points in polygons):
        raise ValueError("Reference points must be four finite pairs per polygon.")
    scores = np.array([[polygon_iou(quad, points) for _, points in polygons]
                       for _, quad in active]).reshape(len(active), len(polygons))
    row, column = linear_sum_assignment(scores, maximize=True)
    matched = [(i, j) for i, j in zip(row, column) if scores[i, j] > 0]
    return {
        "metric": "panel_boundary_iou_against_legacy_operator_roi",
        "prediction_sha256": hashlib.sha256(metrics_bytes).hexdigest(),
        "reference_sha256": hashlib.sha256(reference_bytes).hexdigest(),
        "matches": [{"tile": active[i][0], "reference": polygons[j][0], "iou": scores[i, j]}
                    for i, j in matched],
        "unmatched_tiles": [name for i, (name, _) in enumerate(active)
                            if i not in {a for a, _ in matched}],
        "unmatched_references": [name for j, (name, _) in enumerate(polygons)
                                 if j not in {b for _, b in matched}],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("reference_rois", type=Path)
    parser.add_argument("--reference-size", nargs=2, type=int, required=True, metavar=("WIDTH", "HEIGHT"))
    args = parser.parse_args()
    if min(args.reference_size) <= 0:
        parser.error("Reference width and height must be positive.")
    print(json.dumps(evaluate(args.metrics, args.reference_rois, args.reference_size), indent=2))
