"""Plot the evaluated counters without embedding CCTV or track identities."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "study-moving-count"))
from media import h264


def render(series, output):
    palette = {"history": "#192f4c", "fixed": "#8794a7", "work": "#087e79", "auto": "#c86133"}
    plt.rcParams.update({"font.size": 10, "axes.labelcolor": palette["history"]})
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 6.78), dpi=100)
    fig.patch.set_facecolor("#f4f6f9")
    fig.subplots_adjust(left=.075, right=.96, bottom=.15, top=.81, hspace=.42)
    fig.text(.075, .927, "Parking count from movement evidence", size=23, weight="bold",
             color=palette["history"])
    fig.text(.075, .876, "Historical comparison   /   10-second samples   /   Local development video",
             size=11, color="#3d566a")
    minutes = np.array(series["times_s"]) / 60
    cursor = []
    for ax, target, name in zip(axes, ("unique", "occupied"), ("Historical unique count", "Historical occupied spaces")):
        propose = series["counters"]["decision_time"]
        ax.step(minutes, series["truth"][target], where="post", label=name, color=palette["history"], lw=2.3)
        ax.step(minutes, propose["A"], where="post", label="A/B/C and flow trial", color=palette["fixed"], ls=":", lw=2)
        ax.step(minutes, propose["D"], where="post", label="Work D (decision time)", color=palette["work"], lw=2)
        ax.step(minutes, series["auto"]["motion_gate"], where="post", label="Automatic D trial", color=palette["auto"], ls="--")
        ax.set(xlim=(0, 20.5), ylim=(16.75, 20.65), ylabel="Count")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.legend(loc="lower center", ncol=4, fontsize=8)
        cursor.append(ax.axvline(0, color=palette["history"], alpha=.4, lw=1, visible=False))
    axes[-1].set_xlabel("Recording time (minutes)")
    footer = fig.text(.075, .047, "Hypothesis replay   /   Facility-boundary crossings unverified",
                      color=palette["history"], weight="bold")
    fig.savefig(output / "count-comparison.png", dpi=145)
    for line in cursor:
        line.set_visible(True)

    def frames():
        for t in np.linspace(0, 20.5, 120):
            for line in cursor:
                line.set_xdata([t, t])
            footer.set_text(f"Replay {int(t):02d}:{int(t % 1 * 60):02d}   /   Decisions use evidence available by the displayed time")
            fig.canvas.draw()
            yield cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)

    h264(output / "results-demo.mp4", 12, frames())
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    render(json.loads(args.series.read_bytes()), args.output)
