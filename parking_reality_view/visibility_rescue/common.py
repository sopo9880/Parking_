"""VR01: local only. Predictions, rows, model bytes and per-item hashes stay out of git."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "evidence_bridge"))
from localio import BASE, HOME, TEMP, TEMP_SHA, check, read, save, sha, encode, lock, restore

WORK = Path(os.environ.get("VR_WORK", HOME / "ParkingVisibilityRescue20261217")).resolve()
if any((p / ".git").exists() for p in [WORK, *WORK.parents]) or WORK.is_relative_to(ROOT.parent):
    raise ValueError("VR_WORK belongs outside the checkout")
STORE = TEMP.parent
REPORT = ROOT / "reports/visibility-rescue"
os.environ.update(YOLO_CONFIG_DIR=str(WORK / "settings"), PARKING_DETECTOR=str(STORE))
DETECT = ROOT / "parking_detector"
sys.path.insert(1, str(DETECT))


def inputs(*paths):
    deps = [HERE / "PROTOCOL_ko.md", HERE / "common.py", ROOT / "evidence_bridge/localio.py", *paths]
    return {str(f.relative_to(ROOT).as_posix()): sha(f) for f in deps}


def consume(name):
    doc = read(WORK / (name + ".seal.json"))
    for f, expected in doc["config"]["code"].items():
        check(ROOT / f, expected)
    for f, expected in doc["outputs"].items():
        check(WORK / f, expected)
    return doc


def values(name):
    consume(name)
    return read(WORK / (name + ".json"))
