"""Offline EB01 I/O and pinned observations. Private files never live below a checkout."""
from pathlib import Path
import hashlib
import json
import os
import sys

if not __debug__:
    raise RuntimeError("EB01 verification requires assertions enabled")

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPORT = BASE / "reports/evidence-bridge"
HOME = Path(os.environ.get("EVIDENCE_HOME", os.getenv("LOCALAPPDATA", str(Path.home())))).resolve()
WORK = Path(os.environ.get("EVIDENCE_WORK", HOME / "ParkingEvidenceBridge20261217")).resolve()
if any((p / ".git").exists() for p in [WORK, *WORK.parents]) or WORK.is_relative_to(BASE.parent):
    raise ValueError("Private study output must be outside every checkout")
CLOCK = HOME / "ParkingClockGeometry"
TEMP = HOME / "ParkingDetectorQuality/temporal-stream"
PUBLIC = HOME / "ParkingTemporalOverlap/public"
IMAGES = Path(os.environ.get("EVIDENCE_CNR", Path.home() / "OneDrive/Desktop/parking_slot_engine"
                             / "user_data/datasets/metapklot_cnr/upstream_full/CNRPark-EXT"))
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", YOLO_OFFLINE="true",
                  HF_HUB_OFFLINE="1", DO_NOT_TRACK="1", HF_HUB_DISABLE_TELEMETRY="1",
                  YOLO_CONFIG_DIR=str(WORK / "settings"), LOCALAPPDATA=str(HOME))


def offline(event, args):
    if event == "socket.connect":
        raise PermissionError("EB01 runs without network access")


sys.addaudithook(offline)
import numpy as np  # noqa: E402

CNR = {
    "parking-boxes-local.json": "5f69b4d6e3107bf5d7f1aa655e16ecd42653baddeb26929ad796799febee4cb8",
    "parking-inference-local.json": "06bd103e0c57c63fa88fd85e891867368af05689c2b49bbb792b6c4c5f35e3f9",
    "three-local.json": "62148c4ffc60ff3508403e19a16160d28a2a6080f68ab4807c174813e5fd9579",
    "consensus-local.json": "ea75a1875c5b3fd599572143ebaccfa6e5fddc3150ca1ab07ac99d84416811e5",
}
IMAGES_SHA = "4979c501e6bc7a9ded5d74edb166ed51b86d1306ec2b3714a46aae06d8cda9bc"
TEMP_SHA = "13d840d28889aad3e11f6a84f1aef71040514235f5ef8e637b667be444b215a2"
WEIGHT_SHA = "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7"
EPFL_SHA = "10c46701adb4150f469ac74f4f7fde7b858f353cb4e8ee95d103cc0a4410b86a"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, digest):
    if sha(path) != digest:
        raise ValueError("Wrong bytes for " + path.name)
    return path


def read(path):
    return json.loads(path.read_bytes())


def encode(obj, pretty=False):
    def convert(k):
        if isinstance(k, (np.generic, np.ndarray)):
            return k.tolist()
        raise TypeError(str(type(k)))
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, default=convert,
                      indent=2 if pretty else None, separators=None if pretty else (",", ":"))


def save(path, data, pretty=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(encode(data, pretty) + "\n", encoding="utf8", newline="\n")
    tmp.replace(path)
    return sha(path)


def fingerprint(*names):
    return {name: sha(HERE / name) for name in names}


def restore(path, files, config):
    if not path.exists():
        return False
    m = read(path)
    if m["config"] != config:
        raise ValueError("Use a new EVIDENCE_WORK directory for changed predictions")
    for f in files:
        check(f, m["outputs"][f.name])
    return True


def lock(path, files, config, **stats):
    if path.exists():
        raise FileExistsError(path.name)
    return save(path, dict(config=config, outputs={f.name: sha(f) for f in files}, **stats), True)
