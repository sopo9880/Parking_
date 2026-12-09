"""Render public aggregate metrics and a local inspector for the blind record."""
import argparse
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare import CAMS
from score import read_sealed


METHODS = (
    ("direct_point", "Work visual", "#128277"),
    ("yolov8m_960", "YOLOv8m 960", "#547c96"),
    ("r84_E", "R84 E", "#a1aab0"),
    ("causal_crop_recheck", "Causal crop recheck", "#c8793b"),
)


def panel_chart(ax, metrics):
    cameras = ["Upper left", "Lower left", "Lower right"]
    p = metrics["panel_comparison"]
    x = np.arange(3)
    for k, (key, label, color) in enumerate(METHODS):
        if key not in p[CAMS[0]]:
            continue
        bars = ax.bar(x + (k - 1.5) * .18, [p[c][key]["mae"] for c in CAMS], .17, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set(xticks=x, xticklabels=cameras, ylim=(0, 2.65), ylabel="MAE (vehicles)",
           title="Camera counts · all 124 samples")
    ax.legend(loc="upper right", frameon=False, ncols=2)


def aggregate_chart(ax, metrics):
    agg = metrics["aggregate_comparison"]
    keys = ("unique_without_seed_same_scored_rows", "unique_seeded_relative", "unique_fixed18_same_scored_rows",
            "occupied_visual_proxy", "occupied_fixed18")
    labels = ["Unique · unseeded visual", "Unique · seeded visual", "Unique · fixed seed",
              "Occupied · visual proxy", "Occupied · fixed seed"]
    values = [agg[k]["mae"] for k in keys]
    b = ax.barh(labels, values, color=["#128277", "#128277", "#a1aab0", "#547c96", "#a1aab0"], height=.55)
    ax.invert_yaxis()
    ax.bar_label(b, fmt="%.3f", padding=5)
    ax.set(xlim=(0, max(values)+1.7), xlabel="MAE (count)",
           title="Global levels · unique n=123, occupied n=124")


def scope_chart(ax, metrics):
    agg = metrics["interval_groups"]
    keys = ("unique_change", "occupancy_change", "neither_changes")
    labels = ["Unique changed", "Occupancy changed", "Neither changed"]
    n = [agg[key]["n"] for key in keys]
    seen = [agg[key]["moving_vehicle_seen_at_either_endpoint"] for key in keys]
    b = ax.barh(labels, np.array(seen)/n, color="#128277", height=.55)
    ax.bar_label(b, labels=[f"{a}/{b}" for a, b in zip(seen, n)], padding=4)
    ax.invert_yaxis()
    ax.set(xlim=(0,1.10), xlabel="Fraction with motion at either endpoint",
           title="Moving vehicles by interval type")


def render(metrics, public, local):
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False, "figure.facecolor":"#f6faf8",
                         "axes.facecolor":"#f6faf8", "font.size":11, "axes.titleweight":"bold"})
    plots = (panel_chart, aggregate_chart, scope_chart)
    fig = plt.figure(figsize=(12, 8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.2, 1))
    axes = (fig.add_subplot(grid[0, :]),fig.add_subplot(grid[1, 0]),fig.add_subplot(grid[1, 1]))
    for plot, axis in zip(plots, axes, strict=True):
        plot(axis, metrics)
    fig.savefig(public / "count-comparison.png",dpi=164)
    plt.close(fig)
    for i, plot in enumerate(plots):
        fig, ax = plt.subplots(figsize=(12.8,7.2),layout="constrained")
        fig.suptitle("Parking Reality View · Direct video counts", fontsize=23, fontweight="bold")
        plot(ax, metrics)
        fig.savefig(local / f"public-slide-{i}.png",dpi=100)
        plt.close(fig)
    subprocess.run(["ffmpeg","-y","-v","error","-framerate","1/4","-i",str(local/"public-slide-%d.png"),
                    "-frames:v","288","-vf","fps=24","-c:v","libx264","-pix_fmt","yuv420p",
                    "-movflags","+faststart",str(public/"count-demo.mp4")],check=True)


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>로컬 차량 직접 계수</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{background:#10191e;color:#deeeee;margin:34px;font:16px system-ui}
h1{color:#ace5d9}p{color:#bad1d3}label{display:block;margin:12px 0}input{width:min(720px,90vw)}
#panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px}
article{padding:12px;background:#182830;border-radius:8px}
.frame{width:100%;aspect-ratio:480/292;background-repeat:no-repeat;background-size:200% var(--height);
background-position:var(--col) var(--row)}
</style>
<h1>로컬 CCTV 직접 차량 계수</h1><p>역사 정답을 열기 전에 봉인한 영상 판정</p>
<label>시각 <output id="time"></output><br><input type="range" id="position" min="0" max="123" value="0"></label>
<div id="panels"></div><p id="summary"></p>
<script>
const data=__ROWS__;
const cams=['top_left','bottom_left','bottom_right'], labels=['좌상 CCTV','좌하 CCTV','우하 CCTV'];
const source=document.querySelector('#position');
const target=document.querySelector('#panels');
function show(i){
 const item=data[i], group=Math.floor(i/8)+1, section=i%8, row=Math.floor(section/2), col=section%2;
 const nRows=group===16?2:4;
 document.querySelector('#time').value=item.time_s+'초';
 target.replaceChildren();
 for(const [j,cam] of cams.entries()){
   const panel=item.panels[cam], a=document.createElement('article'), h=document.createElement('h2');
   h.textContent=labels[j]; a.append(h);
   const frame=document.createElement('div'); frame.className='frame';frame.setAttribute('role','img');frame.setAttribute('aria-label',labels[j]+' 원본 패널');
   frame.style.backgroundImage='url(sheets/'+cam+'-'+String(group).padStart(2,'0')+'.png)';
   frame.style.setProperty('--height',nRows*100+'%');
   frame.style.setProperty('--col',col*100+'%');
   frame.style.setProperty('--row',row/(nRows-1)*100+'%'); a.append(frame);
   const text=document.createElement('p');
   text.textContent='확인 '+panel.confirmed_distinct_visible+'대 · 시각 추정 '+panel.estimate_visible+'대 · 이동 '+panel.movement_evidence_at_sample+'대 · 조작 중 일시 정지 '+panel.temporary_stop_during_maneuver+'대';
   a.append(text);target.append(a);
 }
 const groupCount=item.aggregate.visible_unique_point_assuming_remaining_unmatched_are_distinct;
 document.querySelector('#summary').textContent='화면 합산 '+item.aggregate.panel_visible_sum+'대 · 일부 대응 후보만 차감한 추정 '+groupCount+'대 · 실제 전체 고유 차량 수 미확인';
}
source.oninput=()=>show(Number(source.value));show(0);
</script></html>"""


def run(local, public):
    metrics = json.loads((public/"metrics.json").read_bytes())
    rows = read_sealed(local/"direct-count-sealed.json")
    (local/"viewer-local.html").write_text(PAGE.replace("__ROWS__",json.dumps(rows,ensure_ascii=False)),encoding="utf-8")
    render(metrics, public, local)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("local", "public"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
