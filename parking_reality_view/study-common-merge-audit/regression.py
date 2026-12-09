"""Re-score the previous holdout as development, and the two older regression sets."""
import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from audit import HERE,old,read,replay,summarize,RECIPE_PATH,save
from corrected import Corrected


def run(out):
    cv.setNumThreads(2)
    out.mkdir(parents=True,exist_ok=False)
    keys=(*old.MODES,"J_corrected")
    factory=old.engines
    def expanded(fps,include_compat=False):
        return {**factory(fps,include_compat),"J_corrected":Corrected(fps)}
    with patch.object(old,"MODES",keys),patch.object(old,"engines",expanded):
        old.phase_development(out/"classic.json")
    recipe=read(RECIPE_PATH)
    trial=[{"case":[p["name"],fps,seed],"results":replay(p,fps,seed,recipe,Corrected)}
           for p in recipe["profiles"] for fps in recipe["fps"] for seed in recipe["seeds"]]
    branches=summarize(trial)
    previous=Counter(row["first"]["branch"] for row in branches["totals"]["I_stationary"]["targets"])
    proposed=Counter(row["first"]["branch"] for row in branches["totals"]["J_corrected"]["targets"])
    tallies={}
    for flag in ("identifiable","ambiguous"):
        names={p["name"] for p in recipe["profiles"] if bool(p.get("ambiguous"))==(flag=="ambiguous")}
        tallies[flag]={}
        for k in keys:
            rows=[r["scored"] for clip in trial if clip["case"][0] in names
                  for r in clip["results"][k].values()]
            tally=Counter()
            for row in rows:
                tally.update(row)
            tallies[flag][k]={"subjects":len(rows),**dict(tally)}
    save(out/"old-validation.json",{"cases":branches,"validation_development_scores":tallies,
               "first_branch_baseline":dict(previous),"first_branch_corrected":dict(proposed)})
    past=read(out/"classic.json")
    original=past["base_challenges"]["J_corrected"]["recovered"]
    wrong=past["base"]["J_corrected"]["wrong_clip"]
    extra=past["extension"]["identifiable"]["metrics"]["J_corrected"]["recovered"]
    a=tallies["identifiable"]["J_corrected"]
    b=tallies["ambiguous"]["J_corrected"]
    ctrl=past["controls"]
    stationary=past["base_by_case"]["stationary_decoy"]
    by_profile=tallies
    pass_gates={"original_recovery_24":original>=24,"original_zero_wrongs":wrong==0,
           "expanded_recovery_41":extra>=41,"old_holdout_wrong_targets_lower":a["wrong_clip"]<13,
           "old_holdout_ambiguous_zero":b["wrong_clip"]==0,
           "normal_observation_retention":ctrl["J_corrected"]["correct_steps"]>=.95*ctrl["I_stationary"]["correct_steps"],
           "stationary_development_recovery_preserved":stationary["J_corrected"]["recovered"]>=stationary["I_stationary"]["recovered"]}
    save(out/"development-gates.json",pass_gates)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    run(cli.parse_args().out)
