"""Export local-only temporal review intervals without assignment labels."""
import argparse
from pathlib import Path
import subprocess

from frames82 import VIEWS,save
from observe83 import load


def main(root,r83):
    folder=root/"viewer"/"review"/"intervals"
    folder.mkdir(parents=True,exist_ok=True)
    records=[]
    for t in VIEWS:
        summary=load(root/"replay/metrics.json")["views"][t]
        candidates=summary["R83_vs_R82_case_times"]
        outcomes=load(root/"replay"/t/"visibility-clearances.json")
        requests=[("count-difference",x["frame"]) for x in candidates[:2]]
        requests.extend(("appearance-clearance",x["tick"]) for x in outcomes[:1])
        for group,tick in requests:
            seconds=max(0,tick/2-4)
            name=f"{t}-{group}-{tick}.mp4"
            subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-ss",str(seconds),"-i",str(r83/"reality-view"/t/"cctv.mp4"),
             "-t","10","-an","-c:v","libx264","-pix_fmt","yuv420p",str(folder/name)],check=True)
            records.append({"camera":t,"sample_tick":tick,"start_seconds":seconds,"duration_seconds":10,
                            "file":name,"purpose":group,"human_label":None})
    save(folder/"index.json",records)
    (folder/"index.html").write_text('<!doctype html><meta charset=utf-8><title>연구 84 · 연속 검수 구간</title><body style="max-width:900px;margin:24px auto;background:#151e28;color:white;font:16px system-ui"><a style="color:#94ced9" href="../index.html">36프레임 검수 도구</a><h1>연속 검수 구간</h1><p>검출 및 추적 차이가 발생한 10초 구간입니다. 차량 동일성과 이탈 여부에 대한 사람 정답은 없습니다.</p>'+"".join(
       f'<h2>{v["camera"]} · {v["start_seconds"]:.1f}s</h2><video src="{v["file"]}" controls preload="metadata" width="480"></video>' for v in records),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("r83",type=Path)
    main(**vars(p.parse_args()))
