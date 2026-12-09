"""Dispatch the original 180-second comparison only after the frozen synthetic gate."""
import argparse
from pathlib import Path
from unittest.mock import patch

from benchmark import MODES, SETTINGS
from crossing import Engine, Selective
from archive import read, save
import field


def factory(mode,fps,base,flow):
    if mode in MODES[-2:]:
        return Selective(mode,fps,base,flow,SETTINGS)
    return Engine(mode,fps,base,flow)


def main(report,root,video,monitor,out):
    synthetic=read(report)
    if not synthetic["field_eligible"] or not all(synthetic["gate"].values()):
        print("Synthetic gate failed. No field frames opened.")
        return
    with patch.object(field,"MODES",MODES),patch.object(field,"Engine",factory):
        field.run(root,video,monitor,out)
    report=read(out/"field.json")
    checks={}
    for fps,groups in report["all_modes"].items():
        c=groups["all"]["C_hybrid"]
        checks[fps]={}
        for mode in MODES[-2:]:
            current=groups["all"][mode]
            extra=100*(current["anchor_unknown"]-c["anchor_unknown"])/c["anchor_slots"]
            checks[fps][mode]={"detection_fraction":current["detector_points"]/max(1,c["detector_points"]),
                               "extra_unknown_percentage_points":extra,
                               "within_tolerance":current["detector_points"]>=
                                      SETTINGS["field_min_detection_fraction"]*c["detector_points"] and
                                      extra<=SETTINGS["field_max_missing_increase_pp"]}
    save(out/"gate.json",checks)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("report","root","video","monitor","out"):
        cli.add_argument(name,type=Path)
    main(**vars(cli.parse_args()))
