"""Measure coherent body motion in one camera at a time."""
import cv2 as cv
import numpy as np


def center(box):
    return (box[:2] + box[2:]) / 2


def body_motion(previous, current, first, second, blockers=()):
    """Estimate an image-plane similarity, with conservative failure on clutter."""
    h, w = previous.shape
    size = first[2:] - first[:2]
    lo = np.maximum(0, np.floor(first[:2] + .12 * size)).astype(int)
    hi = np.minimum((w, h), np.ceil(first[2:] - .12 * size)).astype(int)
    if min(hi-lo) < 7:
        return None, "small"
    x1, y1 = lo
    x2, y2 = hi
    mask = np.zeros_like(previous)
    mask[y1:y2, x1:x2] = 255
    for blocker in blockers:
        left, top, right, bottom = np.clip(np.rint(blocker).astype(int), 0, (w,h,w,h))
        mask[top:bottom,left:right] = 0
    mask[(previous <= 12) | (previous >= 238)] = 0
    points = cv.goodFeaturesToTrack(previous, 48, .025, 2, mask=mask)
    if points is None or len(points) < 5:
        return None, "texture"
    settings = dict(winSize=(15, 15), maxLevel=3)
    later, forward, _ = cv.calcOpticalFlowPyrLK(previous, current, points, None, **settings)
    if later is None:
        return None, "flow"
    back, backward, _ = cv.calcOpticalFlowPyrLK(current, previous, later, None, **settings)
    if back is None:
        return None, "flow"
    targets = later[:, 0]
    margin = .12 * (second[2:] - second[:2])
    valid = ((forward.ravel() > 0) & (backward.ravel() > 0)
             & (np.linalg.norm(back[:,0] - points[:,0], axis=1) <= 1)
             & (targets >= second[:2]-margin).all(axis=1)
             & (targets <= second[2:]+margin).all(axis=1))
    if valid.sum() < 5:
        return None, "forward_backward"
    source = points[valid, 0]
    targets = targets[valid]
    displacement = np.linalg.norm(targets-source, axis=1)
    moving = displacement >= 1.1
    expected = center(second)-center(first)
    if np.linalg.norm(expected) >= max(2, .13*size[0]) and moving.sum() < 5:
        return None, "static_conflict"
    if moving.sum() >= 5 and moving.mean() >= .50:
        source, targets = source[moving], targets[moving]
    matrix, inliers = cv.estimateAffinePartial2D(source, targets, method=cv.RANSAC,
                                                 ransacReprojThreshold=1.2)
    if matrix is None or inliers.sum() < 5 or inliers.mean() < .60:
        return None, "incoherent"
    retained = source[inliers.ravel().astype(bool)]
    if (np.ptp(retained, axis=0) < np.maximum(2, .17*size)).any():
        return None, "concentrated"
    predicted = matrix @ np.r_[center(first), 1.]
    delta = predicted-center(first)
    scale = float(np.hypot(matrix[0,0], matrix[1,0]))
    if not .62 <= scale <= 1.6 or np.linalg.norm(delta-expected) > max(4., .36*size[0]):
        return None, "box_conflict"
    angle = float(np.degrees(np.arctan2(matrix[1,0], matrix[0,0])))
    return (delta, scale, angle), "supported"
