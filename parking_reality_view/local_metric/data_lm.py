"""LM01: exact upstream numerical release. Never read video or site records."""
import os, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"motion_sign"
REPORT=HERE.parent/"reports"/"local-metric"
sys.path.insert(0,str(OLD))
import sources
from sources import name, digest, write, read, store

DEV=(1,2,10,11)
AM=(15,17,19)
PM=(24,25,28)
TEST=AM+PM
BASE="6ef1701d9c347daecca339f674a365c42a1d44e8"
UPSTREAM=("sources.py","corpus.py","blind.py","motion.py","measure.py","units.py","judge.py")


def check_scene(i):
    d=read(store()/"inputs.json") if (store()/"inputs.json").exists() else None
    if d:
        if (REPORT/"inputs.json").exists() and d!=read(REPORT/"inputs.json"):
            raise ValueError("changed inputs")
        expect={r["file"]:r["sha256"] for r in d["files"] if r["file"].startswith(f"DJI_{i:04d}_")}
    elif i in DEV:
        d=read(OLD.parent/"reports"/"motion-sign"/"inputs.json")
        expect={r["file"]:r["sha256"] for r in d["files"] if r["file"].startswith(f"DJI_{i:04d}_")}
    else:
        raise ValueError("no test inventory")
    if len(expect)!=5 or any(digest(store()/"annotations"/p)!=h for p,h in expect.items()):
        raise ValueError("source hash")
    return expect


def offline(event,args):
    if event in ("socket.connect","socket.getaddrinfo"):
        raise PermissionError("offline LM01")


if __name__=="__main__":
    sources.REPORT=REPORT
    sources.get(False,DEV+TEST,2)
    for i in DEV+TEST:
        check_scene(i)
    print("Validated 50 files: 4 development + 6 new evaluation scenes.")
