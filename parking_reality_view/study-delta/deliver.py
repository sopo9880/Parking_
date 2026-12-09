"""Build privacy-safe charts and test UI, plus local-only visual gate candidates."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from field import CAMS, read_records, save


def load(path):
    return json.loads(path.read_bytes())


def png(path,im):
    ok,data=cv.imencode(".png",im)
    if not ok:
        raise OSError(f"Unable to encode {path.name}")
    path.write_bytes(data.tobytes())


def case_audit(root,media,event_list):
    audit=root/"cases"
    audit.mkdir(exist_ok=True)
    caps=[cv.VideoCapture(str(x)) for x in media]
    rows=[]
    try:
        for n,case in enumerate(event_list,1):
            cam=CAMS.index(case["camera"])
            cap=caps[cam]
            tiles=[]
            timeline=[max(0,case["tick"]-4),case["tick"],min(2460,case["tick"]+4)]
            for t in timeline:
                cap.set(cv.CAP_PROP_POS_FRAMES,t)
                success,frame=cap.read()
                if not success:
                    raise OSError("Cannot read local case interval")
                if t==case["tick"]:
                    box=case["start_box"] if case["proposal"]=="IN" else case["end_box"]
                    a,b,c,d=np.rint(box).astype(int)
                    cv.rectangle(frame,(a,b),(c,d),(100,225,255),2,cv.LINE_AA)
                b=cv.copyMakeBorder(frame,0,26,0,0,cv.BORDER_CONSTANT,value=(24,30,35))
                cv.putText(b,f"{case['camera']} | monitor {t/2:.1f}s", (8,288),cv.FONT_HERSHEY_SIMPLEX,.45,(235,236,238),1)
                tiles.append(b)
            output=audit/f"case-{n:02}.png"
            png(output,np.hstack(tiles))
            rows.append({"id":n,"case":case["proposal"],"image":output.name,"decision":"Excluded: no verified whole-scope boundary."})
    finally:
        for cap in caps:
            cap.release()
    save(audit/"review-index.json",rows)
    html=['<!doctype html><meta charset="utf-8"><title>로컬 화면 경계 검수</title>',
          '<body style="font:16px system-ui;background:#101b24;color:#f2f8fc"><h1>화면 경계 후보 9건</h1>',
          '<p>전후 2초와 후보 순간입니다. 확정된 물리 경계와 통과 방향은 미확인입니다.</p>']
    for r in rows:
        html.append(f'<h2>후보 {r["id"]} · {r["case"]}</h2><img style="width:min(100%,1440px)" src="{r["image"]}">')
    (audit/"index.html").write_text("\n".join(html),encoding="utf-8")


def charts(ev,synth,events,pub):
    data=np.array([[r["tick"]/120,r["truth"],*r["counts"].values()] for r in ev])
    t,y,a,b,c,d,e=data.T
    names=("Historical unique label","A · direct panel sum","B · R84 E panel sum","C · R86 event panel sum","D / E · initial-only field")
    colors=("#177d84","#577f99","#ac547d","#9b793e","#174c37")
    fig,ax=plt.subplots(figsize=(10,4.4),layout="constrained")
    for v,label,color in zip((y,a,b,c,d),names,colors,strict=True):
        ax.step(t,v,where="post",label=label,color=color,linewidth=1.85)
    ax.set(xlabel="Time in recording (min)",ylabel="Vehicle count",title="Historical comparison · 123 post-initialization timestamps")
    ax.grid(alpha=.17)
    ax.legend(frameon=False,ncol=2)
    fig.savefig(pub/"vehicle-count-comparison.png",dpi=160)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11.3,4.35),layout="constrained")
    ax=axs[0]
    for v,label,color in zip((a,b,c,d),("A","B","C","D/E"),colors[1:],strict=True):
        ax.plot(t,np.cumsum(v-y),label=label,color=color,linewidth=1.7)
    ax.axhline(0,color="black",linewidth=.6)
    ax.set(xlabel="Time (min)",ylabel="Signed vehicle-sample sum",title="Historical cumulative error")
    ax.legend(frameon=False)
    ax.grid(alpha=.17)
    ax=axs[1]
    for name,label,linestyle,color in [("D","D · missed entry","-","#006b68"),
            ("E_sensor_idealized","E · ideal scoped sensor","--","#9d533d"),("E_sensor_noisy","E · noisy sensor",":","#63508a")]:
        trace=synth["single_miss_long_drift"]
        ax.step([r["tick"]/120 for r in trace],[r[name]-r["truth"] for r in trace],where="post",label=label,ls=linestyle,color=color)
    ax.set(xlabel="Simulated time (min)",ylabel="Instantaneous error (vehicles)",title="Synthetic · one missed entry")
    ax.grid(alpha=.17)
    ax.legend(frameon=False)
    fig.savefig(pub/"cumulative-error.png",dpi=160)
    plt.close(fig)
    counts=Counter((e["camera"],e["proposal"]) for e in events)
    fig,ax=plt.subplots(figsize=(7.9,3.9),layout="constrained")
    x=np.arange(3)
    for i,(direction,color) in enumerate((("IN","#438a90"),("OUT","#bf7545"))):
        values=[counts[c,direction] for c in CAMS]
        bars=ax.bar(x+(i-.5)*.3,values,width=.28,label=f"Image-edge {direction} proposal",color=color)
        ax.bar_label(bars)
    ax.set_xticks(x,["Top left","Bottom left","Bottom right"])
    ax.set(ylabel="Candidate episodes",title="Actual field cases · physical gate unverified")
    ax.set_ylim(0,4.8)
    ax.legend(frameon=False)
    ax.text(.5,.65,"Accepted parking-scope crossings: 0",transform=ax.transAxes,ha="center",color="#243b4d")
    fig.savefig(pub/"event-case-summary.png",dpi=160)
    plt.close(fig)


def run(a):
    public=a.public
    private=a.root/"viewer"
    private.mkdir(exist_ok=True)
    names=[]
    for cam in CAMS:
        name=f"{cam}.mp4"
        dst=private/name
        if not dst.exists():
            shutil.copy2(a.r83/"reality-view"/cam/"cctv.mp4",dst)
        names.append(name)
    run=a.root/"field"
    timeline=list(read_records(run/"timeline.jsonl"))
    ev=load(run/"evaluation-local.json")
    candidates=sorted(load(run/"fov-candidates.json"),key=lambda v:max(v["tick"],v["other_tick"]))
    eval_payload=[[r["tick"],r["truth"],list(r["error"].values())] for r in ev]
    charts(ev,load(run/"synthetic-local.json"),candidates,public)
    case_audit(a.root,[private/f for f in names],candidates)
    # Frame payload is aggregated counts only; the public view carries no individual target, box or source media.
    deck=[[v["tick"],*list(v["counts"].values())[:3],v["entries"],v["exits"]] for v in timeline]
    stripped=[[max(o["tick"],o["other_tick"])+(3 if o["proposal"]=="OUT" else 0),
        CAMS.index(o["camera"]),o["proposal"],o["edge"]] for o in candidates]
    template=Path(__file__).with_name("view.html").read_text(encoding="utf-8-sig")
    for scope,dest in ((False,public/"test-ui.html"),(True,private/"index.html")):
        d={"frames":deck,"eval":eval_payload,"events":stripped,"private":scope,"videos":names if scope else []}
        html=template.replace("__PAYLOAD__",json.dumps(d,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c"))
        if scope:
            html=html.replace("검증된 진입·이탈만 차량 수에 반영","검증된 진입·이탈만 차량 수에 반영 · <a href='../cases/index.html'>로컬 경계 후보 검수</a>")
        dest.write_text(html,encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","r83","public"):
        p.add_argument(key,type=Path)
    run(p.parse_args())
