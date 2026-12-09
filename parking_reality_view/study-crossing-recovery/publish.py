"""Render the anonymous synthetic metrics, with the conditional field status."""
import argparse
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark import MODES, sums
from archive import read,save


def publish(local,out):
    data=read(local)
    base=data["standard"]
    challenge=data["challenge"]
    clean=data["expanded"]["identifiable"]
    ambiguous=data["expanded"]["ambiguous"]
    positive,negative=clean["metrics"],ambiguous["metrics"]
    if data["field_eligible"]:
        raise ValueError("This outcome requires the separately verified field result before publication")
    data["field"]={"run":False,"reason":"expanded_identifiable_recovery_below_preregistered_gate"}
    data["whole_video_and_cross_camera"]={"run":False}
    profiles={}
    for name,rows in data["expanded_profiles"].items():
        profiles[name]={}
        for fps in (2,5):
            fixtures=[r for r in rows if r["fps"]==fps]
            subjects=[{mode:r["scores"][mode][key] for mode in MODES}
                      for r in fixtures for key in r["scores"]["F_crossing"]]
            states=Counter()
            for r in fixtures:
                states.update(r["F_states"])
            profiles[name][str(fps)]={"clips":len(fixtures),"tracked_targets":len(subjects),
                                      "metrics":sums(subjects),"F_states":dict(states)}
    data["expanded_profiles"]=profiles
    save(out/"metrics.json",data)
    x=np.arange(len(MODES))
    fig,axes=plt.subplots(1,3,figsize=(12.7,4.4),layout="constrained")
    scheme=[("#246986","Recovered"),("#b15b30","Wrong merge")]
    for i,(color,name) in enumerate(scheme):
        values=[
            ([challenge[k]["recovered"] for k in MODES] if i==0 else [base[k]["wrong_clip"] for k in MODES]),
            ([positive[k]["recovered"] for k in MODES] if i==0 else [positive[k]["wrong_clip"] for k in MODES]),
            ([negative[k]["recovered"] for k in MODES] if i==0 else [negative[k]["wrong_clip"] for k in MODES])
        ]
        for axis,heights in zip(axes,values,strict=True):
            bars=axis.bar(x+(.5 if i else -.5)*.33,heights,width=.33,color=color,label=name)
            axis.bar_label(bars,padding=2,fontsize=8)
    axes[0].set(title="Frozen synthetic clips",ylabel="Clips",ylim=(0,31))
    axes[0].legend(fontsize=8,frameon=False)
    axes[1].set(title="Extended: identifiable crossings",ylabel="Tracked targets (of 54)",ylim=(0,62))
    axes[1].axhline(.75*clean["tracked_targets"],color="#555555",linestyle="--",linewidth=1)
    axes[2].set(title="Extended: indistinguishable crossings",ylabel="Tracked targets (of 18)",ylim=(0,18))
    for axis in axes:
        axis.set_xticks(x,list("ACDEF"))
        axis.grid(axis="y",alpha=.20)
        axis.set_axisbelow(True)
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("local",type=Path)
    cli.add_argument("out",type=Path)
    publish(**vars(cli.parse_args()))
