"""Learn functional camera regions from parked detections and curved motion paths."""
import cv2 as cv
import numpy as np

from motion import SIZE, position

W, H = SIZE
SCALE = 4
DIMS = (H // SCALE + 1, W // SCALE)
LABELS = "UAPE"
BORDER = .06


def image_point(box):
    return np.clip(np.rint(position(box) / SCALE).astype(int), 0, (DIMS[1] - 1, DIMS[0] - 1))


def probe(mask, pos):
    x, y = np.clip(np.rint(pos / SCALE).astype(int), 0, (DIMS[1] - 1, DIMS[0] - 1))
    return LABELS[mask[y, x]]


def ellipse(canvas, box, *, portal=False):
    x, y = image_point(box)
    span = max(12, box[2] - box[0])
    height = max(12, box[3] - box[1])
    axes = (max(2, round(span * (.40 if portal else .23) / SCALE)),
            max(2, round(height * (.40 if portal else .16) / SCALE)))
    cv.ellipse(canvas, (int(x), int(y)), axes, 0, 0, 360, 1, -1)


def stationary_footprints(older, newer):
    from motion import match
    fill = np.zeros(DIMS, np.uint8)
    for i, j in match(older, newer, .14).items():
        row = newer[j]
        if np.linalg.norm(position(older[i]) - position(row)) <= max(4, (row[2] - row[0]) * .045):
            ellipse(fill, row)
    return fill


def directed_border(path, at_end):
    if len(path) < 3:
        return False
    endpoint = path[-1] if at_end else path[0]
    seconds, box = endpoint
    window = [row for t, row in path if .45 <= abs(seconds - t) <= 2.25]
    if not window:
        return False
    other = window[0] if at_end else window[-1]
    dx, dy = position(box) - position(other)
    span = max(14, box[2] - box[0])
    minimum = max(4., .14 * span)
    return ((box[0] < BORDER * W and dx < -minimum)
            or (box[2] > (1 - BORDER) * W and dx > minimum)
            or (box[1] < BORDER * H and dy < -minimum)
            or (box[3] > (1 - BORDER) * H and dy > minimum))


def approach_vector(path, at_end):
    if len(path) < 3:
        return None
    timestamp, endpoint = path[-1] if at_end else path[0]
    near = [(t, box) for t,box in path if .5 <= abs(timestamp-t) <= 2.8]
    if not near:
        return None
    interior = near[0][1] if at_end else near[-1][1]
    shift = position(interior) - position(endpoint)
    distance = float(np.linalg.norm(shift))
    if distance < max(9, .22 * (endpoint[2]-endpoint[0])):
        return None
    return shift / distance


def recurrent_blind_routes(starts, losses):
    region = np.zeros(DIMS, np.uint8)
    support_pairs = 0
    for start_t, start_box, inbound in starts:
        for end_t, end_box, return_vector in losses:
            if abs(start_t-end_t) < 15 or inbound @ return_vector < .6:
                continue
            radius = max(16,min(36,.50 * (start_box[2]-start_box[0] + end_box[2]-end_box[0])))
            if np.linalg.norm(position(start_box)-position(end_box)) > radius:
                continue
            ellipse(region,start_box,portal=True)
            ellipse(region,end_box,portal=True)
            support_pairs += 1
    return region, support_pairs

def learn(stops, snapshots, episodes):
    if snapshots <= 0:
        raise ValueError("No calibration snapshots")
    paths = np.zeros(DIMS, np.uint16)
    portal_episodes = np.zeros(DIMS, np.uint16)
    starts, losses = [], []
    for episode in episodes:
        path = episode["path"]
        positions = np.array([position(row) for _, row in path])
        if np.linalg.norm(np.ptp(positions, axis=0)) < 23:
            continue
        footprint = np.zeros(DIMS, np.uint8)
        for (ta, a), (tb, b) in zip(path[:-1], path[1:], strict=True):
            gap = np.linalg.norm(position(b) - position(a))
            width = max(14, a[2] - a[0], b[2] - b[0])
            if tb - ta <= 1.05 and 2 <= gap <= width * 1.1:
                cv.line(footprint, tuple(image_point(a)), tuple(image_point(b)), 1,
                        max(2, round(.42 * width / SCALE)))
        paths += footprint
        portal = np.zeros(DIMS, np.uint8)
        if directed_border(path, False):
            ellipse(portal, path[0][1], portal=True)
        if episode["reason"] == "LOST" and directed_border(path, True):
            ellipse(portal, path[-1][1], portal=True)
        portal_episodes += portal
        inward = approach_vector(path, False)
        outward = approach_vector(path, True)
        if inward is not None:
            starts.append((*path[0], inward))
        if outward is not None and episode["reason"] == "LOST":
            losses.append((*path[-1], outward))

    parks = stops >= .25 * snapshots
    support = (paths >= 2) | ((paths >= 1) & (stops < .12 * snapshots))
    # A modest closing joins discretization gaps without filling an entire bend.
    aisle = cv.morphologyEx(support.astype(np.uint8), cv.MORPH_CLOSE, np.ones((3,3),np.uint8)).astype(bool)
    interior_portal, pair_count = recurrent_blind_routes(starts, losses)
    connector = ((portal_episodes >= 2) | (interior_portal > 0)) & (cv.dilate(aisle.astype(np.uint8), np.ones((9,9),np.uint8)) > 0) & ~parks
    mask = np.zeros(DIMS, np.uint8)
    mask[aisle] = LABELS.index("A")
    mask[parks] = LABELS.index("P")
    mask[connector] = LABELS.index("E")
    return mask, {
        "region_pct": {key: round(100 * float(np.mean(mask == i)), 3) for i, key in enumerate(LABELS)},
        "multi_episode_aisle_pct": round(100 * float(np.mean((paths >= 2) & (mask == 1))), 3),
        "parking_snapshots": snapshots, "calibration_motion_paths": len(episodes),
        "recurrent_blind_endpoint_pairs": pair_count,
        "connector_components": cv.connectedComponents(connector.astype(np.uint8))[0] - 1,
    }
