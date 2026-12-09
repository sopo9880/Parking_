"""Charts and public aggregate viewer, with local-only CCTV review and evidence."""
import argparse
import json
from pathlib import Path
import shutil

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from field import CAMS
from replay import read


def fill(template,where,payload):
    text=template.read_text(encoding="utf-8-sig").replace("__PAYLOAD__",
           json.dumps(payload,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c"))
    where.write_text(text,encoding="utf-8")


def charts(metrics,trace,root):
    field=metrics["field"]["field_clip_modes"]
    syn=metrics["synthetic"]["metrics"]
    names=list(field)
    short=["2 Hz","5 Hz","10 Hz","2 Hz + motion"]
    figure,(a,b)=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    x=np.arange(4)
    for j,(k,c) in enumerate((("DEPARTURE_CANDIDATE","#47819d"),("POSITION_LEFT","#347c70"),("FOV_EXIT","#b88a54"))):
        a.bar(x+(j-1)*.24,[field[m]["emitted"].get(k,0) for m in names],.21,label=k.replace("_"," ").title(),color=c)
    a.set_xticks(x,short,rotation=12)
    a.set(ylabel="Emitted field hypotheses",title="Same 15 source windows")
    a.legend(frameon=False,fontsize=8)
    tags=["R86_2","new_2","new_5","new_10","new_hybrid"]
    for j,(k,typ,c,label) in enumerate((("POSITION_LEFT","tp","#347c70","Position TP / 4"),
          ("POSITION_LEFT","fp","#a96657","Position false proposals"),("FOV_EXIT","tp","#47819d","FOV TP / 7"))):
        b.bar(np.arange(5)+(j-1)*.24,[syn[m][k][typ] for m in tags],.21,color=c,label=label)
    b.set_xticks(range(5),["R86 2 Hz",*short],rotation=12)
    b.set(ylabel="Synthetic event count",title="Known truth · event scopes separated")
    b.legend(frameon=False,fontsize=8)
    figure.savefig(root/"cadence-events.png",dpi=160)
    plt.close(figure)
    figure,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    data=np.asarray(trace)
    time=data[:,0]/60
    axes[0].step(time,data[:,1],where="post",label="Historical aggregate",color="#ab7b40")
    axes[0].plot(time,data[:,2],label="18 seed · no verified physical crossings",color="#227b73")
    axes[0].set(xlabel="Monitor time (minutes)",ylabel="Vehicles",title="Count path and historical scope")
    axes[0].legend(frameon=False)
    axes[1].plot(time,np.cumsum(data[:,2]-data[:,1]),color="#467da0")
    axes[1].set(xlabel="Monitor time (minutes)",ylabel="Vehicles × samples",title="Signed cumulative sample error")
    for a in axes:
        a.grid(alpha=.18)
    figure.savefig(root/"count-delta-reference.png",dpi=160)
    plt.close(figure)


def examples(a,clips,private):
    # Actual grayscale panels and transient detections stay local.
    marks=[]
    for which in (2,4,8):
        clip=clips[which]
        camera=CAMS.index(clip["record"]["camera"])
        with np.load(a.root/"native"/f"clip-{which:02}.npz") as cache:
            gray=cache["gray"][:,camera]
        predictions=read(a.root/"native"/f"clip-{which:02}.json")
        tiles=[]
        for t in (3,5,6,7,9):
            image=cv.cvtColor(gray[t*10],cv.COLOR_GRAY2BGR)
            recent=[e for e in clip["branches"]["10Hz"] if e["camera"]==CAMS[camera] and abs(e["time"]-t)<.65]
            for q in predictions[t*10][camera]:
                a1,b1,c1,d1=np.rint(np.asarray(q["box"])/2).astype(int)
                cv.rectangle(image,(a1,b1),(c1,d1),(95,180,239),1)
            layer=cv.copyMakeBorder(image,0,30,0,0,cv.BORDER_CONSTANT,value=(23,32,40))
            cv.putText(layer,f"t={t}s | {len(recent)} nearby states",(6,155),cv.FONT_HERSHEY_SIMPLEX,.41,(235,239,241),1,cv.LINE_AA)
            tiles.append(layer)
        fn=f"native-case-{which+1:02}.png"
        okay,data=cv.imencode(".png",np.hstack(tiles))
        if not okay:
            raise OSError("Local evidence rendering")
        (private/fn).write_bytes(data.tobytes())
        marks.append(f'<h2>현장 후보 {which+1}</h2><img src="{fn}" style="width:min(100%,1200px)">')
    (private/"native-evidence.html").write_text('<!doctype html><meta charset="utf-8"><title>로컬 고속 근거</title>'+''.join(marks),encoding="utf-8")


def run(a):
    local=a.root/"viewer"
    local.mkdir(exist_ok=True)
    videos=[]
    for cam in CAMS:
        dest=local/f"{cam}.mp4"
        if not dest.exists():
            shutil.copy2(a.r83/"reality-view"/cam/"cctv.mp4",dest)
        videos.append(dest.name)
    dir=Path(__file__).parent
    m=read(a.public/"metrics.json")
    cases=read(a.root/"blind-key-local.json")
    clips=read(a.root/"replay"/"clips-local.json")
    trace=read(a.root/"count-trace-local.json")
    blind_payload={"cases":[{"id":r["case"],"start":r["start"]} for r in cases],"videos":videos}
    base=dir.parent/"study-observability"/"blind.html"
    fill(base,local/"blind.html",blind_payload)
    fill(dir/"evidence.html",local/"index.html",{"videos":videos,"clips":clips})
    examples(a,clips,local)
    charts(m,trace,a.public)
    fill(dir/"public.html",a.public/"test-ui.html",{"blind":len(cases),"cases":m["field"]["field_edge_case_audit"],
         "synthetic":m["synthetic"]["metrics"],"trace":trace})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","r83","public"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
