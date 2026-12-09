"""Create privacy-safe aggregate metrics and count comparison chart."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_field import read


def publish(work,report):
    metrics=read(work/"field-metrics-v2.json")
    dense=read(work/"dense"/"metrics.json")
    dense["selection"]=dense.pop("ranked_12s_segment_selection",dense.get("selection"))
    metrics["dense_gpu_probe"]=dense
    metrics["release_decision"]={"research_lowest_unique_mae":"2 FPS seeded motion-persistence",
        "engine_adopted":False,"lowest_MAE_without_correct_size_change":True,"cameras_verified_link":0}
    (report/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    plotted=read(work/"scored-local-series.json")
    times=np.asarray(plotted["times"])/60
    target=np.asarray(plotted["historical"]["unique"])
    graph=plotted["counts"]["2"]
    fig,axs=plt.subplots(2,1,figsize=(10,6.4),layout="constrained",sharex=True)
    names=[("fixed_18","Fixed 18","#676767"),("prior_work","Archived Work","#386a9a"),
           ("seed18_motion_persistence","Graph + persistent counts","#07836a")]
    axs[0].step(times,target,where="post",color="#121212",label="Historical unique count",lw=1.9)
    for key,label,color in names:
        result=np.asarray(graph[key])
        axs[0].step(times,result,where="post",color=color,label=label,alpha=.85,lw=1.4)
        axs[1].plot(times,np.cumsum((result-target).astype(int)),color=color,label=label,lw=1.6)
    axs[0].set(title="Hyundai CCTV · 2 FPS development comparison",ylabel="Vehicles",ylim=(15.8,23.1))
    axs[1].set(xlabel="Elapsed minutes",ylabel="Cumulative signed error\n(vehicle-samples)")
    axs[1].axhline(0,color="#999999",linewidth=.75)
    for ax in axs:
        ax.grid(axis="y",alpha=.23)
        ax.spines[["right","top"]].set_visible(False)
    axs[0].legend(loc="upper left",ncol=2,frameon=False,fontsize=8)
    fig.savefig(report/"comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("report",type=Path)
    publish(**vars(cli.parse_args()))
