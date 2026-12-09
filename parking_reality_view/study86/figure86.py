"""Plot observed field Count MAE and instance-level synthetic failure without private imagery."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from observe83 import load


def run(source,dest):
    metrics=load(source)
    field=metrics["event_field"]
    m=metrics["event_synthetic"]
    fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    colors=["#305e75","#137e7c","#d48339","#627288"]
    ax=axs[0]
    methods=("A_direct","B_r84_E","E_event","F_event_graph")
    labels=("Direct","R84 E","Event","Event + map")
    x=np.arange(3)
    for i,(method,name) in enumerate(zip(methods,labels,strict=True)):
        ax.bar(x+(i-1.5)*.19,[cam["count"][method]["mae"] for cam in field.values()],.18,label=name,color=colors[i])
    ax.set_xticks(x,["Top left","Bottom left","Bottom right"])
    ax.set_ylabel("Count MAE (vehicles)")
    ax.set_title("Field history · same 56 ticks each")
    ax.legend(frameon=False,loc="upper center",ncols=2)
    ax.set_ylim(0,2.5)
    ax.grid(axis="y",alpha=.16)
    ax=axs[1]
    cases=("missed_departure","similar_replacement_same_space","bad_initial_count")
    x=np.arange(len(cases))
    for i,(mode,label) in enumerate((("indefinite","Indefinite"),("fixed_8s","8-second memory"),("event","Event"))):
        ax.bar(x+(i-1)*.23,[m[k]["counts"][mode]["longest_extra_run_s"] for k in cases],.22,label=label,color=colors[i])
    ax.axhline(1,color="#971d20",ls="--",linewidth=1,label="1-second gate")
    ax.set_xticks(x,["Missed\ndeparture","Same-space\nidentity swap","Bad initial\ndetection"])
    ax.set_ylabel("Longest wrong retention (seconds)")
    ax.set_title("Synthetic · instance-level ground truth")
    ax.legend(frameon=False,loc="upper center",ncols=2,fontsize=8)
    ax.set_ylim(0,44)
    ax.grid(axis="y",alpha=.16)
    fig.suptitle("Parking Reality View — Study 86",fontsize=16,fontweight="semibold")
    fig.savefig(dest,dpi=160,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("metrics",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    run(a.metrics,a.dest)
