"""Build anonymous study media and an independent local evidence viewer."""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate import read
from pixels import CAMS

SUMMARY = (
    ("통행", "중앙 통행로 통과", "차체 전면이 나타난 뒤 중앙에서 측면이 보이고 화면 가장자리로 이동했습니다."),
    ("주차", "주차열 진입과 정지", "차체가 통행로에서 여러 차례 전후진한 뒤 같은 주차열에 정지했습니다."),
    ("위치 이탈", "주차 위치 이탈", "측면 주차열에서 나온 차량이 회전해 통행로로 이동했습니다. 주차장 전체의 경계는 확인되지 않았습니다."),
    ("동시 관측", "두 화면에서 비슷한 조작", "좌하와 우하의 차체가 반대 방향으로 움직이는 장면이 겹칩니다. 카메라 연결과 동일 차량 판단은 미검증입니다."),
    ("가림", "부분 가림과 움직임 구분", "장면 일부를 차체나 다른 물체가 가렸습니다. 가려진 자리의 점유는 확인할 수 없습니다."),
)


def heatmap(local, cam):
    layers = [cv2.resize(np.load(local / f"{kind}-{cam}.npy").astype(np.float32), (12, 7), interpolation=cv2.INTER_AREA)
              for kind in ("activity", "contact")]
    scaled = [np.sqrt(layer / max(float(layer.max()), 1e-9)) for layer in layers]
    return np.around(.4 * scaled[0] + .6 * scaled[1], 3).tolist()


def chart(metrics, output):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"figure.facecolor":"#f4f8f7",
                         "axes.facecolor":"#f4f8f7","axes.labelcolor":"#243235"})
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.6), layout="constrained")
    fig.suptitle("Vehicle motion and count evaluation", x=.03, ha="left", fontweight="bold")
    activity = metrics["visual_vehicle_activity_intervals"]
    ax = axes[0]
    ys = [activity["changed"], activity["steady"]]
    ns = [activity["changed_n"], activity["steady_n"]]
    ax.barh([0, 1], [a / b for a, b in zip(ys, ns)], color=["#118576", "#7a9e9a"], height=.48)
    for i, (a, b) in enumerate(zip(ys, ns)):
        ax.text(a / b + .025, i, f"{a}/{b}", va="center")
    ax.set(yticks=[0,1], yticklabels=["Changed", "Steady"], xlim=(0,1), title="Intervals with visual motion",
           xlabel="Fraction of historical intervals")
    ax.invert_yaxis()
    ax = axes[1]
    u, o = metrics["historical_unique"], metrics["historical_occupied"]
    x = np.arange(2)
    for offset, name, values, color in [
        (-.16,"Fixed 18",[u["fixed18"]["mae"],o["fixed18"]["mae"]],"#7a9e9a"),
        (.16,"Visual",[u["work_scope_counter"]["mae"],o["work_local_activity_proxy"]["mae"]],"#118576"),
    ]:
        ax.bar(x+offset,values,.31,label=name,color=color)
    ax.set(xticks=x,xticklabels=["Unique count","Occupied spaces"], ylim=(0,1.08),title="Count error", ylabel="MAE")
    ax.legend(loc="upper right",frameon=False)
    ax = axes[2]
    panel = metrics["panel_counts_after_t0"]
    x = np.arange(3)
    for i, (name, display, color) in enumerate([
        ("yolov8m","YOLOv8m","#7a9e9a"),("r84_E","R84 E","#118576"),("r86_E","R86 E","#345967"),
    ]):
        ax.bar(x + (i-1)*.24,[panel[k][name]["mae"] for k in CAMS],.22,label=display,color=color)
    ax.set(xticks=x,xticklabels=["Upper left","Lower left","Lower right"],ylim=(0,2.45),title="Panel count diagnostic",ylabel="MAE")
    ax.legend(loc="upper right",frameon=False)
    fig.savefig(output, dpi=172)
    plt.close(fig)


def run(local, public):
    metrics = read(public / "metrics.json")
    panels = list(zip(("좌상 CCTV", "좌하 CCTV", "우하 CCTV"), [heatmap(local, k) for k in CAMS]))
    data = {
        "stats": [["25", "영상 판정 사례"], ["9 / 14", "역사 순변화 중 행동 관측"],
                  ["0", "실제 집계 경계 확인"]],
        "panels": panels,
        "cases": [dict(tab=tab, title=title, text=body) for tab,title,body in SUMMARY],
    }
    import json
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    (public / "viewer.html").write_text(template.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    cases = read(local / "observation-sealed.json")["events"]
    detailed = {
        "L2":"top_left-39", "L3":"top_left-136", "L4":"top_left-144", "L10":"top_left-1221",
        "B1":"bottom_left-239", "B6":"bottom_left-1009", "C1":"bottom_right-239",
        "C7":"bottom_right-1013", "C8":"bottom_right-1048",
    }
    data["cases"] = [
        {"tab": item["id"], "title": f'{item["camera"]} · {item["start"]:g}–{item["end"]:g}초 · {item["type"]}',
         "text": f'{item["direction"]} / {item["evidence"]}',
         "image": f'dense/{detailed[item["id"]]}-0.png' if item["id"] in detailed else None}
        for item in cases
    ]
    (local / "viewer-local.html").write_text(template.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    chart(metrics, public / "count-comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("local", "public"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.local, args.public)
