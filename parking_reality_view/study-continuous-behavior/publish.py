"""Generate only aggregate JSON and a chart for publication."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def publish(local, report):
    field=json.loads((local/"field-summary.json").read_bytes())
    synthetic=json.loads((local/"synthetic.json").read_bytes())
    (report/"metrics.json").write_text(json.dumps({"field":field,"synthetic":synthetic},
                                           ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    fig, axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    modes=list(field["methods"])
    for idx,k in enumerate(modes):
        row=field["methods"][k]
        n=row["retrospective_candidates"]
        axes[0].bar(idx,n,color="#06765b",width=.62)
        axes[0].text(idx,n+.025,str(n),ha="center")
    axes[0].set_xticks(range(5),list("ABCDE"))
    axes[0].set(ylim=(0,1.25),yticks=[0,1],ylabel="Candidate pairs",
                title="Field replay: retrospective candidates")
    x=np.arange(3)
    ax=axes[1]
    for offset,(metric,color,label) in enumerate([
        ("true_links","#06765b","Correct links (8 true pairs)"),
        ("false_links","#b44829","False merges (3 negative pairs)")]):
        values=[row[metric] for row in synthetic["totals"].values()]
        bars=ax.bar(x+(offset-.5)*.28,values,width=.28,color=color,label=label)
        ax.bar_label(bars,padding=2)
    ax.set_xticks(x,list("CDE"))
    ax.set(title="Synthetic cases with known identity",ylabel="Pairs",ylim=(0,10))
    ax.legend(loc="upper right",fontsize=8,frameon=False)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
    fig.savefig(report/"comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("local",type=Path)
    cli.add_argument("report",type=Path)
    publish(**vars(cli.parse_args()))
