"""Export charts and a label-free 37-clip queue separate from aggregate results."""
import argparse
import json
from pathlib import Path
import random
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from field import CAMS,save
from seal import read,sha


def markup(template,destination,payload):
    src=template.read_text(encoding="utf-8-sig")
    data=json.dumps(payload,separators=(",",":"),ensure_ascii=False).replace("<","\\u003c")
    destination.write_text(src.replace("__PAYLOAD__",data),encoding="utf-8")


def figure(a,results,rows):
    names="ABCDEF"
    metrics=results["algorithms"]
    x=np.arange(len(names))
    fig,(left,right)=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for j,(key,label,color) in enumerate((("recall","Changed interval recall","#31818a"),
       ("stationary_interval_false_rate","Unchanged interval alert rate","#bc7c4b"))):
        left.bar(x+(j-.5)*.32,[metrics[k]["unsigned"][key] for k in names],.31,label=label,color=color)
    left.set_xticks(x,list(names))
    left.set(ylim=(0,1.16),ylabel="Proportion of intervals",title="Unsigned visual change, 123 historical intervals")
    left.legend(frameon=False)
    left.grid(axis="y",alpha=.17)
    indices=[r["tick_2hz"]/120 for r in rows]
    right.step(indices,[r["truth"] for r in rows],where="post",color="#6e4c2a",label="Historical aggregate")
    for k,color in zip("DEF",("#447c9c","#36795d","#925878"),strict=True):
        right.plot(indices,[r["experimental_count"][k] for r in rows],color=color,label=f"{k} signed proxy")
    right.axhline(18,color="#72828c",ls="--",label="Fixed 18")
    right.set(xlabel="Recording time (min)",ylabel="Vehicles",title="Experimental integration of proxy signs")
    right.legend(frameon=False,ncol=2,fontsize=8)
    right.grid(alpha=.17)
    fig.savefig(a.public/"visual-change-comparison.png",dpi=160)
    plt.close(fig)
    match=results["blind_matched"]["count_by_algorithm"]
    fig,ax=plt.subplots(figsize=(8.5,4.1),layout="constrained")
    for j,(key,label,c) in enumerate((("positive_active","Changed aggregate","#31818a"),
            ("matched_no_change_active","Matched unchanged aggregate","#bc7c4b"))):
        ax.bar(x+(j-.5)*.31,[match[k][key] for k in names],.30,label=label,color=c)
    ax.set_xticks(x,list(names))
    ax.set(ylim=(0,16),ylabel="Active clips (out of 14 per group)",title="Motion- and time-matched blind review cohort")
    ax.legend(frameon=False)
    ax.grid(axis="y",alpha=.17)
    fig.savefig(a.public/"matched-change-clips.png",dpi=160)
    plt.close(fig)


def run(a):
    private=a.root/"blind"
    private.mkdir(exist_ok=True)
    files=[]
    for c in CAMS:
        name=f"{c}.mp4"
        file=private/name
        if not file.exists():
            shutil.copy2(a.r83/"reality-view"/c/"cctv.mp4",file)
        files.append(name)
    review=read(a.root/"truth-review-local.json")
    full=review["intervals"]
    source=[]
    for item in review["matches"]:
        for key in ("changed_index","no_change_index"):
            t=full[item[key]]["tick_2hz"]/2
            source.append({"time":t,"class":key,"start":min(1218,max(0,t-11))})
    for e in read(a.delta/"field"/"fov-candidates.json"):
        t=e["tick"]/2
        source.append({"time":t,"class":"unverified_image_edge","start":min(1218,max(0,t-6))})
    random.Random(227).shuffle(source)
    case=[{"id":f"V-{i:02}","start":q["start"]} for i,q in enumerate(source,1)]
    if len(case)!=37 or any(set(x)!={"id","start"} for x in case):
        raise ValueError("Unexpected blind review set")
    save(a.root/"blind-review-key-local.json",[r|{"id":c["id"]} for c,r in zip(case,source,strict=True)])
    markup(Path(__file__).with_name("blind.html"),private/"index.html",{"cases":case,"videos":files})
    metrics=read(a.public/"metrics.json")
    if sha(a.root/"sealed.json")!=metrics["seal"]["sha256"]:
        raise ValueError("Changed sealed input")
    figure(a,metrics,full)
    markup(Path(__file__).with_name("public.html"),a.public/"analysis-viewer.html",
           {"changed":metrics["history"]["changed"],"unchanged":metrics["history"]["unchanged"],"blind":len(case),
             "scores":metrics["algorithms"],"cases":metrics["per_change_without_cctv_details"]})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","r83","delta","public"):
        p.add_argument(k,type=Path)
    run(p.parse_args())
