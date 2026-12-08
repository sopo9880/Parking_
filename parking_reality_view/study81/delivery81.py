"""Build the offline study 81 viewer, error plot, examples and synchronized demos."""
import argparse
import json
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np

from playback import encode
from track import VIEWS

GROUPS = ("observed", "estimated", "unknown", "exit_candidates")
COLORS = ((218, 206, 83), (90, 182, 255), (177, 159, 148), (117, 114, 247))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def pack(item):
    return [item["id"], item["state"], item["box"], item["contact"],
            item["reason"], item["last_observed_frame"], item["velocity_px_s"]]


def plot(hist, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(13, 8), sharex=True)
    for i, tile in enumerate(VIEWS):
        items = hist[tile]["historical"]
        x = np.array([r["seconds"] / 60 for r in items])
        truth = np.array([r["truth"] for r in items])
        total = np.array([r["F_conf"] + r["F_est"] for r in items])
        methods = [("R76 archived detector (legacy ROI)", [r["legacy_raw"] for r in items], "#786aa6"),
                   ("R80", [r["research80"] for r in items], "#d57a39"),
                   ("R81 F confirmed + estimated", total, "#007e79")]
        ax, delta = axes[i]
        ax.plot(x, truth, "k.", label="Historical count sample")
        ax.plot(x, [r["F_conf"] for r in items], "--", color="#587e89", label="R81 F confirmed")
        for label, values, color in methods:
            ax.plot(x, values, ".-", ms=2, alpha=.82, color=color, label=label)
            delta.plot(x, np.array(values) - truth, ".-", ms=2, color=color, alpha=.8)
        ax.set_ylabel(tile.replace("_", " ").title())
        delta.axhline(0, color="#77858e", linewidth=.6)
        for panel in (ax, delta):
            panel.grid(alpha=.18)
    axes[0, 0].set_title("Vehicle count at historical sample times")
    axes[0, 1].set_title("Signed error (estimate minus reference)")
    for ax in axes[-1]:
        ax.set_xlabel("Source video minutes")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, .075, 1, 1))
    fig.savefig(output / "historical-errors.png", dpi=150)
    fig.savefig(output / "historical-errors.svg")
    plt.close(fig)


def label(image, value, xy, color=(226, 237, 247), size=.42):
    cv.putText(image, value, xy, cv.FONT_HERSHEY_SIMPLEX, size, (19, 23, 29), 3, cv.LINE_AA)
    cv.putText(image, value, xy, cv.FONT_HERSHEY_SIMPLEX, size, color, 1, cv.LINE_AA)


def iso(point, h=0):
    x, y = point
    return (round(27 + .76*x + .20*y), round(121 + .45*y - .08*x - h))


def draw(frame, groups, graph, tick, b80, recent):
    annotated = frame.copy()
    model = np.full_like(frame, (28, 24, 21))
    for x in range(0, 481, 40):
        cv.line(model, iso((x, 0)), iso((x, 270)), (58, 50, 40), 1, cv.LINE_AA)
    for y in range(0, 271, 30):
        cv.line(model, iso((0, y)), iso((480, y)), (58, 50, 40), 1, cv.LINE_AA)
    by_id = {p["id"]: p["center"] for p in graph["lane_nodes"]}
    for edge in graph["directed_lane_edges"]:
        cv.arrowedLine(model, iso(by_id[edge["from"]]), iso(by_id[edge["to"]]), (154, 117, 72), 1, tipLength=.22)
    for slot in graph["slots"]:
        cv.circle(model, iso(slot["center"]), 6, (177, 139, 110), 1, cv.LINE_AA)
    for group_idx, items in reversed(list(enumerate(groups))):
        color = COLORS[group_idx]
        for uid, state, box, point, _, _, velocity in items:
            if group_idx == 0:
                a, b, c, d = map(round, box)
                cv.rectangle(annotated, (a,b), (c,d), color)
                label(annotated, f"#{uid}", (a,max(12,b-4)), color)
                trail = recent.setdefault(uid, [])
                trail.append((tick, point))
                trail[:] = [p for p in trail if tick-p[0] <= 12]
                for (prev, p), (now, q) in zip(trail, trail[1:]):
                    if now-prev == 1:
                        cv.line(model, iso(p), iso(q), color, 1, cv.LINE_AA)
            x,y = point
            a,b,c,d = box
            dx,dy = max(5,min(19,(c-a)*.16)),max(4,min(12,(d-b)*.20))
            base = [(x-dx,y-dy),(x+dx,y-dy),(x+dx,y+dy),(x-dx,y+dy)]
            top = [iso(p, 9) for p in base]
            cv.polylines(model, [np.array(top)], True, color, 1, cv.LINE_AA)
            if group_idx < 2:
                for p,q in zip(base,top):
                    cv.line(model, iso(p), q, color, 1, cv.LINE_AA)
            px,py = iso(point, 16)
            label(model, f"#{uid} {state}", (max(px-12,0),py), color, .31)
    combined = cv.copyMakeBorder(np.hstack((annotated,model)), 0, 30, 0, 0, cv.BORDER_CONSTANT, value=(20,19,16))
    label(combined, f"CCTV source  {tick/2:07.1f}s | Study 80: {sum(b80[:2])}", (12,287))
    label(combined, f"FUNCTIONAL | observed {len(groups[0])}  estimated {len(groups[1])}  unknown {len(groups[2])}  edge {len(groups[3])}", (489,287))
    return combined


def render(src, video, data, graph, counts, tick):
    capture = cv.VideoCapture(str(src))
    capture.set(cv.CAP_PROP_POS_FRAMES, tick)
    temp = video.with_suffix(".working.mp4")
    writer = cv.VideoWriter(str(temp), cv.VideoWriter_fourcc(*"mp4v"), 8, (960, 300))
    recent = {}
    try:
        if not capture.isOpened() or not writer.isOpened():
            raise RuntimeError(f"Could not open demo input/output {src}")
        for cursor in range(tick,tick+36):
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != (270,480):
                raise RuntimeError(f"Unexpected source frame size or end at {cursor}")
            canvas = draw(frame,data[cursor],graph,cursor,counts[cursor],recent)
            for _ in range(4):
                writer.write(canvas)
    finally:
        capture.release()
        writer.release()
    encode(temp,video)
    temp.unlink()


def evidence(src, events, out):
    use = {"occlusion-hypothesis": {"OCCLUDED"},
           "edge-departure-hypothesis": {"EXIT_CANDIDATE","EXITED"}}
    capture = cv.VideoCapture(str(src))
    for name, states in use.items():
        event = next((e for e in events if e["to"] in states and e["frame"] > 1300),None)
        if not event:
            continue
        frames = []
        for tick in (event.get("last_observed", event["frame"]-1), event["frame"]):
            capture.set(cv.CAP_PROP_POS_FRAMES,tick)
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"Evidence frame unavailable: {src} {tick}")
            if event.get("box"):
                a,b,c,d = map(round,event["box"])
                cv.rectangle(image,(a,b),(c,d),(83,184,244))
            label(image, f"Source {tick/2:0.1f}s  |  last observed box of #{event['id']}", (9,255))
            frames.append(image)
        composite = cv.copyMakeBorder(np.hstack(frames), 0, 26, 0, 0, cv.BORDER_CONSTANT)
        label(composite,f"{event['to']} | {event['reason']} | real event label unavailable", (10,287))
        cv.imwrite(str(out / f"{name}.png"),composite)
    capture.release()


def run(r79, workspace, output):
    output.mkdir(parents=True, exist_ok=True)
    historical = read(workspace / "historical" / "historical-points.json")
    plot(historical,output)
    payload = {}
    for tile in VIEWS:
        print(f"Rendering {tile}",flush=True)
        root = workspace / "lifecycle" / tile
        folder = output / tile
        folder.mkdir(exist_ok=True)
        video = folder / "cctv.mp4"
        shutil.copyfile(r79 / "viewer" / tile / "sampled-cctv.mp4", video)
        trace = rows(root / "stream.jsonl")
        graph = read(root / "graph.json")
        counts = read(root / "counts.json")["B80"]
        variants = {v:[[list(map(pack,r[v][g])) for g in GROUPS] for r in trace] for v in ("F","F_RAW")}
        events = {v: [e for e in rows(root / f"transitions-{v}.jsonl")
                      if e["to"] in ("OCCLUDED","EXIT_CANDIDATE","EXITED") or "IDENTITY" in e.get("reason","")]
                  for v in variants}
        mask = np.load(root / "structure.npz")["structure"]
        mask = cv.resize(mask.astype(np.uint8),(24,14),interpolation=cv.INTER_AREA)
        start = max(range(1300, len(trace)-36, 4), key=lambda i:
                    sum(len(r[1])*2 + len(r[3])*4 + sum(x[1]=="MOVING" for x in r[0])
                        for r in variants["F"][i:i+36]))
        render(video,folder/"synchronized.mp4",variants["F"],graph,counts,start)
        evidence(video,events["F"],folder)
        current = historical[tile]
        payload[tile] = dict(v=variants, events=events, graph=graph, occlusion=mask.tolist(),
                             b80=counts, demo=start, historical={r["tick"]:r["truth"] for r in current["historical"]},
                             legacy=current["legacy_raw"], legacySlots=current["legacy_state_per_frame"])
    template = Path(__file__).with_name("viewer81.html").read_text(encoding="utf-8")
    (output/"index.html").write_text(template.replace("__PAYLOAD__",json.dumps(payload,separators=(",",":"))),
                                    encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("r79","workspace","output"):
        parser.add_argument(key,type=Path)
    run(**vars(parser.parse_args()))
