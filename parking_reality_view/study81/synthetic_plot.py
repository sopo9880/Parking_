import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def render(root, destination):
    with (root / "stress-final" / "synthetic-examples.json").open(encoding="utf-8") as source:
        examples=json.load(source)
    with (root / "stress-final" / "synthetic.json").open(encoding="utf-8") as source:
        metrics=json.load(source)
    titles={
        "park_cover_8s": ("Visible vehicle occlusion", 8),
        "parked_departure_unobserved_2s": ("Parked vehicle departs outside view of detector", 0),
        "edge_exit_2s": ("Outward motion at image boundary", 0),
    }
    styles={"PARKED":"#52a499","MOVING":"#52a499","OBSERVED":"#52a499",
            "OCCLUDED":"#e0a13e","LOST":"#b37048","UNKNOWN":"#9da7b1","EXIT_CANDIDATE":"#cb6774"}
    fig,axes=plt.subplots(3,1,figsize=(12,6))
    for ax,(key,(title,length)) in zip(axes,titles.items()):
        data=examples[key]
        times=[(i-14)/2 for i in range(len(data["frame_outputs"]))]
        for t,out in zip(times,data["frame_outputs"]):
            state=next((o["state"] for group in out.values() for o in group if o["id"]==1),None)
            if state:
                ax.barh(0,.5,left=t,height=.6,color=styles[state])
        ax.axvline(0,color="#262933",linestyle="--")
        if key=="park_cover_8s":
            ax.hlines(1,0,length,color="#69768c",linewidth=6)
            ax.hlines(1.8,0,5,color="#a22f41",linewidth=6)
        else:
            b=metrics[key]["B80"]["ghost_duration_s"]
            if b:ax.hlines(1.8,0,b,color="#a22f41",linewidth=6)
        for e in data["events"]:
            if e["to"]=="EXITED":
                ax.scatter((e["frame"]-14)/2,0,marker="D",c="#8f2348",s=42)
        ax.set_yticks([0,1,1.8],["R81 F state","True occlusion","R80 retained"])
        ax.set_title(title,loc="left",fontsize=11)
        ax.set_xlim(-2,9);ax.set_ylim(-.5,2.2);ax.grid(axis="x",alpha=.22)
    for title,color in styles.items():
        if title in ("MOVING","OBSERVED"):continue
        axes[-1].bar(0,0,color=color,label="Observed" if title=="PARKED" else title)
    axes[-1].scatter([],[],marker="D",c="#8f2348",label="Panel exit confirmed")
    axes[-1].set_xlabel("Seconds from occlusion or departure onset")
    axes[-1].legend(bbox_to_anchor=(.5,-.34),loc="upper center",ncol=6,fontsize=8)
    fig.suptitle("Synthetic cases with known ground truth")
    fig.tight_layout(rect=(0,.06,1,.97))
    fig.savefig(destination,dpi=145)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Plot diagnostic synthetic lifecycle evidence.")
    parser.add_argument("root",type=Path)
    parser.add_argument("destination",type=Path)
    render(**vars(parser.parse_args()))
