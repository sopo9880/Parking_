"""Build timestamped, label-free contact sheets from the cached CCTV panels."""
import argparse
from pathlib import Path

import cv2
import numpy as np

CAMS = ("top_left", "bottom_left", "bottom_right")
TIMES = range(0, 1231, 10)


def write(path, frame):
    ok, data = cv2.imencode(".png", frame)
    if not ok:
        raise OSError(path)
    path.write_bytes(data.tobytes())


def card(frame, timestamp):
    frame = cv2.copyMakeBorder(frame, 22, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 27, 30))
    cv2.putText(frame, f"{timestamp//60:02d}:{timestamp%60:02d}  |  {timestamp}s", (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX, .52, (235, 241, 243), 1, cv2.LINE_AA)
    return frame


def prepare(panels, out):
    out.mkdir(parents=True, exist_ok=True)
    for camera in CAMS:
        source = cv2.VideoCapture(str(panels / camera / "cctv.mp4"))
        if abs(source.get(cv2.CAP_PROP_FPS) - 2.) > .001:
            raise ValueError(f"{camera}: panel cache must be 2 FPS")
        frames, group = [], 0
        for t in TIMES:
            source.set(cv2.CAP_PROP_POS_FRAMES, t * 2)
            ok, frame = source.read()
            if not ok or abs(source.get(cv2.CAP_PROP_POS_FRAMES) - (t * 2 + 1)) > .01:
                raise OSError(f"{camera}: missing sample {t}s")
            frames.append(card(cv2.resize(frame, (480, 270), interpolation=cv2.INTER_LINEAR), t))
            if len(frames) == 8 or t == TIMES[-1]:
                group += 1
                write(out / f"{camera}-{group:02d}.png",
                      np.vstack([np.hstack(frames[i:i + 2]) for i in range(0, len(frames), 2)]))
                frames.clear()
        source.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", type=Path)
    parser.add_argument("out", type=Path)
    prepare(**vars(parser.parse_args()))
