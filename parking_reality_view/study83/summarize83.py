"""Plot study 83 counts and check its pre-registered acceptance conditions."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from frames82 import VIEWS,save
from observe83 import RULE,load


def main(root):
    mapping=load(root/"maps/metrics.json")
    measure=load(root/"evaluation-final/metrics.json")
    detector=load(root/"observations/metrics.json")
    found=load(root/"reality-view/review/queue.json")
    assessment={}
    for tile in VIEWS:
        m=mapping["views"][tile]
        score=measure["views"][tile]["count_metrics"]
        assessment[tile]={"frozen_direct_parity":detector["same_direct_count_frames"][tile]/2461,
                "initial_observed_route_and_dwell":m["maps"]["initial"]["slots"]>=2 and m["maps"]["initial"]["repeated_edges"]>=1,
                "graph_only_MAE_delta":score["D_total"]["mae"]-score["C0_total"]["mae"],
                "operational_R82_MAE_delta":score["D_total"]["mae"]-score["C_total"]["mae"]}
    synth=measure["known_truth_synthetic"]
    evaluation={"protocol":RULE,"detector":detector,"views":measure["views"],"space":mapping,
           "detector_audit":load(root/"detector-audit.json"),"incremental_shadow":load(root/"incremental-shadow.json"),
           "review":found,"synthetic_known_truth":synth,"gates":assessment,
           "synthetic_no_ghost_regression":all((r["D"]["ghost_duration_s"] or 0)<=(r["C0"]["ghost_duration_s"] or 0) for r in synth.values()),
           "synthetic_no_wrong_ID_increase":all(r["D"]["wrong_merges"]<=r["C0"]["wrong_merges"] for r in synth.values()),
           "field_object_and_precise_slot_accuracy":None,"cross_camera_geometry":"FROZEN"}
    save(root/"metrics.json",evaluation)
    fig,axes=plt.subplots(3,2,sharex=True,figsize=(13,8))
    colors={"A_total":"#a15e78","B_direct":"#3772b9","C_total":"#e29b34","D_total":"#228f82"}
    for i,tile in enumerate(VIEWS):
        h=load(root/"evaluation-final"/f"{tile}-historical.json")["counts"]
        t=np.array([x["frame"]/120 for x in h]);n=np.array([x["truth"] for x in h])
        ax,error=axes[i]
        ax.plot(t,n,"k.",label="Historical aggregate")
        for key,color in colors.items():
            pred=np.array([x[key] for x in h])
            ax.plot(t,pred,color=color,label=key,alpha=.85)
            error.plot(t,pred-n,color=color,alpha=.8)
        ax.set_ylabel(tile.replace("_"," ").title())
        error.axhline(0,color="#747d86",linewidth=.6)
        for panel in (ax,error):
            panel.grid(alpha=.24)
    axes[0,0].set_title("Vehicle counts at matching reference times")
    axes[0,1].set_title("Signed error")
    for panel in axes[-1]:
        panel.set_xlabel("Video minutes")
    lines,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(lines,labels,loc="lower center",ncol=5)
    fig.tight_layout(rect=(0,.07,1,1))
    fig.savefig(root/"reality-view/count-errors.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
