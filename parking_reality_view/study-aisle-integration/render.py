"""Publish aggregate counts and known regression outcomes, keeping all site pixels local."""
import argparse
from pathlib import Path

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from run_compare import read
from media import h264
from field_visual import clip

BLUE="#213e63"
ORANGE="#c47746"
TEAL="#137f73"


def setup(series,metrics,public):
    fig, axes=plt.subplots(2,2,figsize=(12,6.78),dpi=100)
    fig.patch.set_facecolor("#f2f5f8")
    fig.subplots_adjust(left=.079,right=.961,top=.791,bottom=.135,wspace=.32,hspace=.58)
    fig.text(.076,.93,"Stationary-neighbor veto",fontsize=23,weight="bold",color=BLUE)
    fig.text(.076,.88,"Aisle tracker integration   /   Same detections and map   /   Full retrospective replay",
             fontsize=11,color=BLUE)
    times=np.array(series["times"])/60
    cursors=[]
    for row,rate in enumerate((2,5)):
        for col,target in enumerate(("unique","occupied")):
            ax=axes[row,col]
            truth=series["history"][target]
            ax.step(times,truth,where="post",color=BLUE,lw=2,label="Historical series")
            for arm,colr in (("base",ORANGE),("guard",TEAL)):
                y=series["predictions"][f"{rate}fps_fixed_map_retrospective_{arm}"]
                ax.step(times,y,where="post",color=colr,lw=1.7,label="Baseline" if arm=="base" else "With veto")
            ax.set(title=f"{rate} FPS  |  {'Unique vehicles' if target=='unique' else 'Occupied spaces'}",
                   xlim=(0,20.5))
            ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
            ax.grid(axis="y",alpha=.22)
            ax.spines[["top","right"]].set_visible(False)
            if row==1:
                ax.set_xlabel("Recording time (min)")
            cursors.append(ax.axvline(0,color=BLUE,lw=1,alpha=.35,visible=False))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="lower right",bbox_to_anchor=(.965,.03),frameon=False,fontsize=9)
    footer=fig.text(.075,.043,"53 → 0 wrong links in three known CCTV regressions",fontsize=10,weight="bold",color=BLUE)
    fig.savefig(public/"count-and-regression.png",dpi=145)
    return fig,cursors,footer


def render(archive,out,public):
    fig,cursors,footer=setup(read(out/"scoring-local.json"),read(public/"metrics.json"),public)
    for cursor in cursors:
        cursor.set_visible(True)
    def frames():
        for t in np.linspace(0,20.5,120):
            for cursor in cursors:
                cursor.set_xdata([t,t])
            footer.set_text(f"Replay {int(t):02d}:{int(t%1*60):02d}   |   Historical development comparison")
            fig.canvas.draw()
            yield cv.cvtColor(np.asarray(fig.canvas.buffer_rgba()),cv.COLOR_RGBA2BGR)
    h264(public/"results-demo.mp4",12,frames())
    plt.close(fig)
    clip(archive,out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("archive","out","public"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    render(a.archive,a.out,a.public)
