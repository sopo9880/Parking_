"""Generate anonymous aggregate artefacts, preserving identity uncertainty."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from source import read


def publish(local,out):
    metrics=read(local/"metrics-local.json")
    for row in metrics.pop("correction_details_local"):
        metrics.setdefault("correction_timing",[]).append({k:row[k] for k in ("t","seen","delta","reason")})
    for episode in metrics["overcount_runs"].values():
        if "later_ledger_rows" in episode:
            episode["later_ledger_rows"]=[{k:r[k] for k in ("t","delta")} for r in episode["later_ledger_rows"]]
    (out/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

    samples=read(local/"series-local.json")
    t=np.asarray(samples["times"])/60
    history=np.asarray(samples["reference"]["unique"])
    options=(("A","A · prior automatic","#a94b34"),("B","B · sparse packets","#9d7a36"),
             ("E","E · adjudication","#406499"),("F","F · with corrections","#008473"),
             ("Work","Archived Work","#7d487f"))
    fig,ax=plt.subplots(1,3,figsize=(12.5,4.2),layout="constrained",
                         gridspec_kw={"width_ratios":(1.15,1.35,1.15)})
    ax[0].step(t,history,where="post",color="#111",label="Historical unique",lw=2)
    for name,label,color in options:
        count=np.asarray(samples["predictions"][name])
        ax[0].step(t,count,where="post",lw=1.2,label=label,color=color)
        ax[1].plot(t,np.cumsum(count-history),lw=1.6,color=color)
    colors=["#3b6d98","#0a7b61"]
    x=np.arange(6)
    rows=metrics["cohorts"]["full_1230"]
    for s,(field,color) in enumerate(zip(("matched","unmatched_local"),colors,strict=True)):
        bars=ax[2].bar(x+(s-.5)*.33,[rows[k]["work_comparison"][field] for k in "ABCDEF"],
                       width=.33,color=color,label="Work time/sign match" if not s else "Unmatched proposals")
        ax[2].bar_label(bars,padding=1,fontsize=8)
    ax[0].set(title="Full observation",xlabel="Minutes",ylabel="Vehicles")
    ax[1].set(title="Cumulative signed error",xlabel="Minutes",ylabel="Vehicle-samples")
    ax[2].set(title="Published proposals",xticks=x,xticklabels=list("ABCDEF"),ylabel="Proposals")
    for a in ax:
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",alpha=.18)
        a.set_axisbelow(True)
    ax[0].legend(frameon=False,fontsize=7,loc="upper left")
    ax[2].legend(frameon=False,fontsize=7)
    fig.savefig(out/"comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("local",type=Path)
    cli.add_argument("out",type=Path)
    publish(**vars(cli.parse_args()))
