"""Summarize the fixed adoption gate and publish only aggregate evidence."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from archive import read, save


def publish(field, synthetic, out):
    scene=read(field)
    tests=read(synthetic)
    pairs=scene["matched_window_experiment"]
    field_gate={}
    for fps,groups in pairs.items():
        clip=groups["all"]
        center,pixel=clip["center"],clip["pixel"]
        field_gate[fps]={
            "more_heldout_anchor_matches":pixel["heldout_detection_overlap"]>center["heldout_detection_overlap"],
            "longer_median_contiguous_span":pixel["continuous_span_s_q25_q50_q75"][1]>
                                             center["continuous_span_s_q25_q50_q75"][1],
            "no_more_stationary_jump_flags":pixel["suspected_stationary_jumps"]<=center["suspected_stationary_jumps"]
        }
    test=tests["totals"]
    synthetic_gate={"higher_recovery":test["pixel"]["recovery_rate"]>test["center"]["recovery_rate"],
                    "zero_wrong_merges":test["pixel"]["wrong_merge_clips"]==0}
    gate=all(all(row.values()) for row in field_gate.values()) and all(synthetic_gate.values())
    summary={"field":scene,"synthetic":tests,"gate":{"passed":gate,"field":field_gate,"synthetic":synthetic_gate,
              "cross_camera_replay_executed":False,"counting_executed":False}}
    save(out/"metrics.json",summary)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    labels=("Box center","Native pixel tracks")
    colors=("#365e91","#057f63")
    x=np.arange(2)
    for offset,(mode,color,label) in enumerate(zip(("center","pixel"),colors,labels,strict=True)):
        pos=x+(offset-.5)*.32
        groups=[pairs[str(fps)]["all"] for fps in (2,5)]
        rates=[100*g[mode]["heldout_detection_overlap"]/max(1,g["held_out_anchor_slots"]) for g in groups]
        bars=axes[0].bar(pos,rates,width=.32,color=color,label=label)
        axes[0].bar_label(bars,fmt="%.1f",padding=2,fontsize=8)
        spans=[g[mode]["continuous_span_s_q25_q50_q75"][1] for g in groups]
        bars=axes[1].bar(pos,spans,width=.32,color=color)
        axes[1].bar_label(bars,fmt="%.2f",padding=2,fontsize=8)
        synthetic_counts=[test[mode]["recovered_clips"],test[mode]["wrong_merge_clips"]]
        bars=axes[2].bar(pos,synthetic_counts,width=.32,color=color)
        axes[2].bar_label(bars,padding=2,fontsize=8)
    axes[0].set(title="Field held-out detection agreement",ylabel="Anchor slots (%)",ylim=(0,105))
    axes[1].set(title="Field continuous trace duration",ylabel="Median seconds")
    axes[2].set(title="Synthetic known identities",ylabel="Clips")
    for ax in axes[:2]:
        ax.set_xticks(x,["2 FPS seeds","5 FPS seeds"])
    axes[2].set_xticks(x,["Recovered\n(out of 30)","Wrong merge\n(out of 48)"])
    axes[0].legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(out/"comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field",type=Path)
    parser.add_argument("synthetic",type=Path)
    parser.add_argument("out",type=Path)
    publish(**vars(parser.parse_args()))
