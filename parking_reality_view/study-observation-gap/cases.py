"""Select windows from sealed observations and isolate Work development references."""
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(BASE/"study-presence-audit"))
from evaluate7 import restore
from assess import near
from source import CAMS


def cases(data,root):
    selected=[]
    used=set()
    whole=data["entire"]
    early=data["cut_180"]
    for label,snapshot in (("early_open",early),("full_unresolved",whole)):
        for key,record in snapshot["D_presence_records"].items():
            if (record["balance"]<=0 if label=="early_open" else record["balance"]==0) or key in used:
                continue
            used.add(key)
            selected.append({"group":label,"presence":key,"balance":record["balance"],
                             "movements":record["movements"]})
    for entry in whole["F_followup"]:
        key=entry["presence"]
        if key is None or key in used:
            continue
        used.add(key)
        record=whole["D_presence_records"][key]
        selected.append({"group":"other_followup","presence":key,"balance":record["balance"],
                         "movements":record["movements"]})
    work,_,_=restore(root)
    for row in work:
        if near(data["direction_schedule"],row,row["t"]):
            continue
        selected.append({"group":"work_direction_gap","balance":None,"workspace_time":row["t"],
                         "direction":row["delta"],"cameras":row["cams_in_note"],"movements":[]})
    # Match the anchor camera, using balanced cases only as comparison for pixel cues.
    grouped={cam:[] for cam in CAMS}
    for key,r in whole["D_presence_records"].items():
        if key not in used and r["balance"]==0 and any(row["presence"]==key for row in whole["D"]):
            grouped[r["movements"][0]["camera"]].append((key,r))
    for row in list(selected):
        if not row["movements"]:
            continue
        camera=row["movements"][0]["camera"]
        if not grouped[camera]:
            continue
        key,r=grouped[camera].pop(0)
        selected.append({"group":"balanced_control","presence":key,"balance":0,
                         "movements":r["movements"]})
    for i,case in enumerate(selected,1):
        case["case"]=i
        if case["movements"]:
            first,last=case["movements"][0],case["movements"][-1]
            case["anchors"]=[("first_motion",first["first_motion"],first),("last_observed",last["last_observation"],last)]
        else:
            case["anchors"]=[("work_window",case["workspace_time"],None)]
    return selected


def times(t,offsets,limit=1230):
    return [round(t+x,1) for x in offsets if 0<=round(t+x,1)<=limit]
