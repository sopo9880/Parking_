"""Publish anonymized metrics, decisions and a count comparison."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from packet_engine import read


def publish(local,out):
    findings=read(local/"metrics-local.json")
    cases=read(local/"case-audit-local.json")
    findings["case_audit"]=[{
        "case":i+1,"work_release_s":v["reference"]["t"],"direction":v["reference"]["delta"],
        "local_release_s":v["local_proposal"]["t"] if v["local_proposal"] else None,
        **{k:v[k] for k in ("cause","detection_slots_with_boxes","moving_slots","flow_witness_slots",
                              "competing_local_links","motion_incident_count","candidate_origins",
                              "same_sign_unmatched_nearby","same_target_detection_verified")}}
        for i,v in enumerate(cases)]
    for run in findings["longest_overcount"].values():
        if "later_ledger_rows" in run:
            run["later_ledger_rows"]=[{k:r[k] for k in ("delta","t")} for r in run["later_ledger_rows"]]
    (out/"metrics.json").write_text(json.dumps(findings,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    plot=read(local/"counts-local.json")
    clock=np.array(plot["times"])/60
    reference=np.asarray(plot["truth"]["unique"])
    arms=plot["predictions"]
    fig,axs=plt.subplots(1,3,figsize=(12.7,4),layout="constrained",
                         gridspec_kw={"width_ratios":[1,1.55,1.35]})
    ids=[("A_fixed","Fixed 18","#777"),("B_work","Archived Work","#375b9c"),
         ("C_auto","Previous automatic","#994735"),("D_graph_persistence","Graph persistence","#a47119"),
         ("E_local","Local packets","#08785e")]
    for ax in axs[:2]:
        ax.step(clock,reference,where="post",color="#181818",label="Historical unique count",lw=1.6)
        for key,name,color in ids:
            ax.step(clock,arms[key],where="post",color=color,label=name,lw=1.25,alpha=.85)
    axs[0].set(title="First 180 seconds",xlim=(0,3),ylabel="Vehicles",xlabel="Minutes")
    axs[1].set(title="Full 20 min 30 s",xlabel="Minutes")
    axs[1].axvspan(910/60,1230/60,color="#375b9c",alpha=.08)
    axs[1].legend(frameon=False,fontsize=7,loc="upper left",ncol=2)
    for key,name,color in ids:
        axs[2].plot(clock,np.cumsum(np.array(arms[key])-reference),color=color,label=name,lw=1.4)
    axs[2].axhline(0,color="#888",lw=.7)
    axs[2].set(title="Cumulative signed error",xlabel="Minutes",ylabel="Vehicle-samples")
    for ax in axs:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.23)
        ax.set_axisbelow(True)
    fig.savefig(out/"comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("local",type=Path)
    cli.add_argument("out",type=Path)
    publish(**vars(cli.parse_args()))
