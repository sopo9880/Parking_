"""Evaluate the preregistered gate before opening local field inputs."""
import argparse
from pathlib import Path
from unittest.mock import patch

from evaluate_variants import SETTINGS, MODES, read, save, engines
import field


def gate(development,validation):
    criteria=SETTINGS["development_gates"]
    i="I_stationary"
    f="F_crossing"
    new=validation["summary"]
    known=new["identifiable"]["metrics"]
    hard=new["ambiguous"]["metrics"]
    return {
        "original_recovery":development["base_challenges"][i]["recovered"]>=criteria["original_recovery_min"],
        "original_zero_wrong_merges":development["base"][i]["wrong_clip"]<=criteria["original_wrong_merges_max"],
        "expanded_recovery":development["extension"]["identifiable"]["metrics"][i]["recovered"]
                            >=criteria["expanded_recovery_min"],
        "expanded_ambiguous_zero_wrong":development["extension"]["ambiguous"]["metrics"][i]["wrong_clip"]
                                        <=criteria["expanded_ambiguous_wrong_max"],
        "controls_retained":development["controls"][i]["correct_steps"]
                             >=criteria["minimum_normal_control_retention"]*development["controls"][f]["correct_steps"],
        "sealed_verified":validation["seal_verified"],
        "sealed_recovery_improved":known[i]["recovered"]>known[f]["recovered"],
        "sealed_wrong_merges_not_increased":known[i]["wrong_clip"]<=known[f]["wrong_clip"],
        "sealed_ambiguous_zero_wrong":hard[i]["wrong_clip"]==0
    }


def conditional(development,validation,result,root=None,video=None,monitor=None,field_out=None):
    selection=gate(read(development),read(validation))
    accepted=all(selection.values())
    execution={"synthetic_gate":selection,"field_eligible":accepted,"field_executed":False}
    if not accepted:
        print("Synthetic gate failed. No field frames opened.")
    elif all(p is not None for p in (root,video,monitor,field_out)):
        def factory(mode,fps,base,flow):
            return engines(fps)[mode]
        with patch.object(field,"MODES",MODES),patch.object(field,"Engine",factory):
            field.run(root,video,monitor,field_out)
        execution["field_executed"]=True
    save(result,execution)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("development","validation","result"):
        cli.add_argument(k,type=Path)
    for k in ("root","video","monitor","field-out"):
        cli.add_argument("--"+k,type=Path)
    conditional(**vars(cli.parse_args()))
