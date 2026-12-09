"""Render local-only evidence clips from original pixels at 5 FPS."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from details import native, region
from pixels import CAMS


def compose(video, monitor, windows, out):
    mapping = np.asarray(json.loads(monitor.read_bytes())["monitor_grid"]["grid_xy"])
    with subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
         "-s", "960x580", "-r", "5", "-i", "pipe:0", "-c:v", "libx264",
         "-vf", "fps=25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE,
    ) as writer:
        for camera, start, end, hz in json.loads(windows.read_bytes()):
            k = CAMS.index(camera)
            # R77 monitor quads are in 960x540 coordinates. Enlarge panel output
            # independently of the full webcam frame used for this comparison.
            panel = np.diag([4.,4.,1.]) @ region(mapping, k)
            for i, gray in enumerate(native(video, start, round((end - start) * hz) + 1, hz)):
                cut = cv2.warpPerspective(gray, panel, (960, 540))
                frame = cv2.copyMakeBorder(cut, 0, 40, 0, 0, cv2.BORDER_CONSTANT, value=20)
                stamp = f"{camera} | source time {start+i/hz:07.2f}s | 5 Hz evidence | local only"
                cv2.putText(frame, stamp, (15, 566), cv2.FONT_HERSHEY_SIMPLEX,.63,225,1,cv2.LINE_AA)
                writer.stdin.write(frame.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Evidence encode failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "monitor", "windows", "out"):
        parser.add_argument(name, type=Path)
    compose(**vars(parser.parse_args()))
