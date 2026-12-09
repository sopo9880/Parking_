"""Publish measured synthetic aggregates and the conditional test decision."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_variants import MODES, read, save


def publish(development,validation,decision,output):
    dev,sealed,gate=map(read,(development,validation,decision))
    save(output/"metrics.json",{"development":dev,"sealed_validation":sealed,"decision":gate})
    x=np.arange(len(MODES))
    panels=[
        (dev["base_challenges"],dev["base"],"Original synthetic suite",30,48,21),
        (dev["extension"]["identifiable"]["metrics"],dev["extension"]["identifiable"]["metrics"],
         "Expanded development suite",54,54,41),
        (sealed["summary"]["identifiable"]["metrics"],sealed["summary"]["identifiable"]["metrics"],
         "Sealed validation",sealed["summary"]["identifiable"]["targets"],
         sealed["summary"]["identifiable"]["targets"],None)
    ]
    fig,axes=plt.subplots(1,3,figsize=(11.8,4.3),layout="constrained")
    for ax,(recover,wrong,title,positives,negatives,threshold) in zip(axes,panels,strict=True):
        for rows,kind,offset,color,label in [
                (recover,"recovered",-.17,"#246986",f"Recovered (of {positives})"),
                (wrong,"wrong_clip",.17,"#b15b30",f"Wrong merge (of {negatives})")]:
            bars=ax.bar(x+offset,[rows[k][kind] for k in MODES],width=.33,color=color,label=label)
            ax.bar_label(bars,padding=2,fontsize=8)
        if threshold:
            ax.axhline(threshold,linestyle="--",linewidth=1,color="#555555")
        ax.set(xticks=x,xticklabels=list("FGHI"),ylabel="Clips / tracked targets",title=title,
               ylim=(0,1.15*max(positives,negatives if positives==negatives else 0)))
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["right","top"]].set_visible(False)
        ax.legend(loc="upper right",fontsize=8,frameon=False)
    fig.savefig(output/"comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("development","validation","decision","output"):
        cli.add_argument(name,type=Path)
    publish(**vars(cli.parse_args()))
