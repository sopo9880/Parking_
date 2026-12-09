"""Publish charts made entirely from historical aggregates and frozen outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CAMS=("top_left","bottom_left","bottom_right")


def read(p):
    return json.loads(p.read_bytes())


def render(a):
    summary=read(a.public/"metrics.json")
    trace=read(a.causal/"plot-ready.json")
    t=np.asarray(trace["seconds"])/60
    y=np.array(trace["historical_unique"])
    pred=np.full(len(t),trace["count_from_gate"])
    fig,axes=plt.subplots(2,2,figsize=(11.4,7),layout="constrained")
    ax=axes[0,0]
    ax.step(t,y,where="post",color="#ac793b",label="Historical unique-count field")
    ax.step(t,pred,where="post",color="#208079",label="All six physical-gate arms and fixed baseline")
    ax.set(title="Historical unique count and gated total",ylabel="Vehicles",xlabel="Elapsed min")
    ax.legend(frameon=False,fontsize=8)
    ax.set_ylim(17.4,20.6)
    changed=[x for x in summary["historical_change_spans"]]
    ax=axes[0,1]
    z=np.array([x["historical_net_delta"] for x in changed])
    ax.bar(np.arange(len(z))+1,z,color=["#268579" if x>0 else "#a96b4a" for x in z])
    ax.axhline(0,color="#29566a",ls="--",label="Model delta (all cases)")
    ax.legend(frameon=False,fontsize=8)
    ax.set(title="14 historical net changes",xlabel="Changed interval, chronological",ylabel="Vehicles / 10 s")
    ax.set_xticks([1,4,7,10,14])
    ax=axes[1,0]
    k=np.arange(3)
    labels=[("R84_E_observed","#6b828f","R84 E currently observed"),("R86_event_observed","#528d87","R86 currently observed"),
      ("new_shared_direct_detector","#aa775c","Shared detector direct")]
    for i,(label,c,d) in enumerate(labels):
        values=[summary["camera_scope"][label][cam]["mae"] for cam in CAMS]
        ax.bar(k+(i-1)*.23,values,.22,color=c,label=d)
    ax.set_xticks(k,["Top left","Bottom left","Bottom right"])
    ax.set(title="Historical per-camera counts (distinct scope)",ylabel="MAE")
    ax.legend(frameon=False,fontsize=8)
    ax=axes[1,1]
    cases=[2,5,10]
    x=np.arange(3)
    for i,(mode,c) in enumerate((("cold","#47828f"),("warm","#bf8956"))):
        chosen=[summary["shared_replay"][f"{hz}Hz-{mode}"]["diagnostic_local_event_count_without_preroll_boundary"]["POSITION_LEFT"] for hz in cases]
        ax.bar(x+(i-.5)*.29,chosen,.28,color=c,label=("12 s input" if mode=="cold" else "30 s pre-roll"))
    ax.set_xticks(x,[f"{z} FPS" for z in cases])
    ax.set(title="Local position-left proposals · 120 paired windows",ylabel="Proposals, not ground truth")
    ax.legend(frameon=False,fontsize=8)
    for ax in axes.flat:
        ax.grid(axis="y",alpha=.18)
    fig.savefig(a.public/"historical-scope-comparison.png",dpi=170,facecolor="white")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("causal","public"):
        p.add_argument(k,type=Path)
    render(p.parse_args())
