"""Publish aggregate comparisons after the fixed one-shot evaluation."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hybrid import HERE, MODES
from archive import read,save


def publish(field,synthetic,out):
    reality=read(field)
    labels=read(synthetic)
    previous=read(HERE/"reports"/"parking-pixel-recovery"/"metrics.json")
    old={fps:{k:previous["field"]["matched_window_experiment"][fps]["all"][k]["heldout_detection_overlap"]
              for k in ("center","pixel")} for fps in ("2","5")}
    base=labels["totals"]["A_center"]
    gates={}
    for mode in MODES[1:]:
        row=labels["totals"][mode]
        gates[mode]={"more_correct_recoveries":row["recovered_clips"]>base["recovered_clips"],
                     "fewer_wrong_merge_clips":row["wrong_merge_clips"]<base["wrong_merge_clips"]}
    passed=[mode for mode in ("C_hybrid","D_recovery") if all(gates[mode].values())]
    summary={"field":reality,"synthetic":labels,
             "historical_unmatched_input_reference":{"field_overlap_counts_only":old,
             "source":"9e2317e, archived reference only; A used held-out anchors and B did not"},
             "adoption_gate":{"checks":gates,"hybrid_arms_passing":passed,
                              "full_video_run":False,"cross_camera_run":False}}
    save(out/"metrics.json",summary)
    fig,axes=plt.subplots(1,3,figsize=(12.6,4.4),layout="constrained")
    colors=["#305483","#947044","#04816a","#7d487f"]
    x=np.arange(len(MODES))
    for fps,offset,color in (("2",-.18,"#305483"),("5",.18,"#04816a")):
        rows=reality["all_modes"][fps]["all"]
        values=[100*rows[mode]["heldout_overlap"]/max(1,rows[mode]["heldout_slots"]) for mode in MODES]
        bars=axes[0].bar(x+offset,values,width=.35,label=f"{fps} FPS seed",color=color)
        axes[0].bar_label(bars,padding=2,fontsize=8,fmt="%.1f")
    scores=[labels["totals"][key] for key in MODES]
    for ax,metric in ((axes[1],"recovered_clips"),(axes[2],"wrong_merge_clips")):
        bars=ax.bar(x,[r[metric] for r in scores],color=colors,width=.7)
        ax.bar_label(bars,padding=3,fontsize=10)
    axes[0].set(title="Field held-out detection agreement",ylabel="Held-out anchors (%)")
    axes[0].legend(frameon=False,fontsize=8)
    axes[1].set(title="Synthetic recovery",ylabel="Clips (of 30)",ylim=(0,30))
    axes[2].set(title="Synthetic wrong merges",ylabel="Clips (of 48)",ylim=(0,8))
    for ax in axes:
        ax.set_xticks(x,list("ABCD"))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(out/"comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("field","synthetic","out"):
        cli.add_argument(name,type=Path)
    publish(**vars(cli.parse_args()))
