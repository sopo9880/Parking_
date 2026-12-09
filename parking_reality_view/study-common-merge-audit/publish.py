"""Publish aggregate comparisons for the audit and independent public test."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit import read,save


def publish(audit,regression,public,output):
    audited=read(audit)
    old=read(regression/"old-validation.json")
    standard=read(regression/"classic.json")
    field=read(regression/"development-gates.json")
    real=read(public)
    if all(field.values()) and real["enough_to_extend"]:
        raise RuntimeError("A passed gate needs a separate field execution record")
    save(output/"metrics.json",{"audit":audited,"development":standard,
                             "old_seal_development":old,"independent_kitti":real,
                             "field_gate":{"development":field,"independent":real["gate"],"executed":False}})
    original,a="I_stationary","J_corrected"
    variants=[original,a]
    anchor=old["validation_development_scores"]["identifiable"]
    development=standard["extension"]["identifiable"]["metrics"]
    fig,axes=plt.subplots(1,3,figsize=(11.8,4.4),layout="constrained")
    data=[
        ([[anchor[k]["recovered"] for k in variants],[anchor[k]["wrong_clip"] for k in variants]],
         ["Recovered","Wrong merge"],"Exposed seal (development)",54),
        ([[development[k]["recovered"] for k in variants],[development[k]["wrong_clip"] for k in variants]],
         ["Recovered","Wrong merge"],"Expanded synthetic suite",54),
        ([[real["scores"][k]["recoveries"] for k in variants],[real["scores"][k]["wrong_target"] for k in variants]],
         ["Recovered\n(of 14 gaps)","Wrong merge\n(of 32 cars)"],"New KITTI validation",32)
    ]
    for ax,(rows,labels,title,fit) in zip(axes,data,strict=True):
        x=np.arange(len(rows))
        for col,name,color,offset in [(0,"I","#375d89",-.18),(1,"J","#087a65",.18)]:
            bars=ax.bar(x+offset,[line[col] for line in rows],width=.34,label=name,color=color)
            ax.bar_label(bars,padding=2,fontsize=9)
        ax.set(xticks=x,xticklabels=labels,title=title,ylabel="Targets or gap episodes",ylim=(0,fit*1.16))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
        ax.legend(frameon=False)
    axes[1].axhline(41,linestyle="--",linewidth=1,color="#555")
    fig.savefig(output/"comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for p in ("audit","regression","public","output"):
        cli.add_argument(p,type=Path)
    publish(**vars(cli.parse_args()))
