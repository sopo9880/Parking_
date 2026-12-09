"""Render score charts and create private replay and aggregate-only shareable UI."""
import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from field import CAMS,read_records
from relative import MODES,sha


def load(path):
    return json.loads(path.read_bytes())


def figures(rows,results,dest):
    v=[r for r in rows if r["tick"]]
    x=[r["tick"]/120 for r in v]
    actual=[r["truth"] for r in v]
    names=["A · Fixed 18","B · Boundary","C · Direct","D · Median","E · Motion","F · Overlap","G · Hybrid"]
    colors=["#46556c","#8b8b9a","#7d4d6a","#007b78","#9e6749","#5672aa","#273b55"]
    y=[[r["count"][k] for r in v] for k in MODES]
    fig,axes=plt.subplots(2,1,figsize=(11,7.4),layout="constrained",height_ratios=(2,1))
    a,b=axes
    a.step(x,actual,where="post",label="Historical unique count",color="#a57229",linewidth=2.1)
    for j in (0,2,3,4,5):
        a.plot(x,y[j],label=names[j],color=colors[j],linewidth=1.55)
        b.plot(x,np.cumsum(np.asarray(y[j])-actual),label=names[j],color=colors[j],linewidth=1.55)
    for r in v:
        if r["changed"]:
            a.axvline(r["tick"]/120,color="#c4ccd1",linewidth=.65,zorder=0)
    a.set(ylabel="Vehicles",title="Relative count against 123 historical labels")
    b.axhline(0,color="#636b74",linewidth=.6)
    b.set(xlabel="Recording time (min)",ylabel="Signed vehicle-sample sum",title="Cumulative signed error")
    a.legend(loc="lower left",ncols=3,frameon=False)
    for ax in axes:
        ax.grid(alpha=.13)
    fig.savefig(dest/"count-change-comparison.png",dpi=160)
    plt.close(fig)
    ds=results["historical"]["reports"]
    fig,ax=plt.subplots(figsize=(10,4.3),layout="constrained")
    count=np.arange(7)
    for k,(key,color,label) in enumerate((("increase_correct","#217f76","Increase direction"),("decrease_correct","#5185a0","Decrease direction"),
                         ("wrong_change_on_stationary_interval","#b77752","False change on stable interval"))):
        values=[ds[m]["count_direction"][key] for m in MODES]
        ax.bar(count+(k-1)*.24,values,width=.22,color=color,label=label)
    ax.set_xticks(count,[n.split(" · ")[0] for n in names])
    ax.set(ylabel="Number of 10-second intervals",title="Direction hits and false changes · 14 changed, 109 unchanged intervals")
    ax.legend(frameon=False)
    ax.grid(axis="y",alpha=.14)
    fig.savefig(dest/"change-response.png",dpi=160)
    plt.close(fig)


def run(a):
    data=load(a.public/"metrics.json")
    frames=list(read_records(a.root/"field"/"timeline.jsonl"))
    if sha(a.root/"field"/"timeline.jsonl")!=data["run"]["sealed_timeline_sha256"]:
        raise ValueError("Published visual input differs from sealed replay")
    reviewed=load(a.root/"review-labels-local.json")
    figures(reviewed,data,a.public)
    owner=a.root/"viewer"
    owner.mkdir(exist_ok=True)
    filenames=[]
    for cam in CAMS:
        basename=f"{cam}.mp4"
        file=owner/basename
        if not file.exists():
            shutil.copy2(a.r83/"reality-view"/cam/"cctv.mp4",file)
        filenames.append(basename)
    shutil.copytree(a.delta/"cases",a.root/"edge-cases",dirs_exist_ok=True)
    counted=[[list(r["count"].values()),r["raw"],r["overlap_ambiguous"]] for r in frames]
    labels=[[r["tick"],r["truth"],list(r["count"].values()),r["changed"]] for r in reviewed]
    report=data["historical"]["reports"]
    stats=[[report[k]["mae"],report[k]["count_direction"]["true_positive_correct_direction"],
           report[k]["count_direction"]["wrong_change_on_stationary_interval"]] for k in MODES]
    template=Path(__file__).with_name("view.html").read_text(encoding="utf-8-sig")
    for local,path in ((True,owner/"index.html"),(False,a.public/"review-ui.html")):
        result={"frames":counted,"review":labels,"stats":stats,"anchor":data["run"]["anchor"],"private":local,"videos":filenames if local else []}
        text=json.dumps(result,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
        path.write_text(template.replace("__PAYLOAD__",text),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","r83","delta","public"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
