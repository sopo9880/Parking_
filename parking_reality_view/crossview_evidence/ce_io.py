"""CE01 study IO. No target references. Only aggregate reports leave the private area."""
import os
from pathlib import Path
import sys
import hashlib
import json

if not __debug__:
    raise RuntimeError("CE01 requires assertions")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORT = ROOT / "reports/crossview-evidence"
HOME = Path(os.getenv("CE_HOME", os.environ.get("LOCALAPPDATA", Path.home()))).resolve()
WORK = Path(os.getenv("CE_WORK", HOME / "ParkingCrossViewEvidence20261217")).resolve()
SITE = HOME / "ParkingMovingCount/aisle"
PA = HOME / "ParkingPersistenceAudit20261217"
OP = HOME / "ParkingOcclusionProbe20261217"
EB = HOME / "ParkingEvidenceBridge20261217"
CLOCK = HOME / "ParkingClockGeometry"
if WORK.is_relative_to(ROOT.parent) or any((d / ".git").exists() for d in [WORK, *WORK.parents]):
    raise ValueError("Keep local outputs outside every checkout")

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", LOCALAPPDATA=str(HOME),
                  EVIDENCE_HOME=str(HOME), EVIDENCE_WORK=str(EB), CLOCK_GEOMETRY=str(CLOCK),
                  HF_HUB_OFFLINE="1", YOLO_OFFLINE="true", DO_NOT_TRACK="1")


def offline(event, args):
    if event == "socket.connect":
        raise PermissionError("Offline experiment")


sys.addaudithook(offline)
import numpy as np  # noqa: E402

FIELD = {
    "gray.npy": "b7b67c43f71dbe3ef33290c16bb4a4cef642c213754bd6448bd8b8ea3ef7d2a7",
    "detections.jsonl": "df84022e7703be7794b47c08ab5c9c46444d2e2c1909081b5786beb0d4d4a9f0",
    "capture.json": "2f7111dedb30b430cceed21d42ff9b481dde282335d6191362ac23f848c7cd06",
}
BOXES = "7c3bd23ea3e521017dd8210a94b32b0ace065151f1f39c3f744fe51d54788171"
T_SEAL = "66d51ce8a1996dc6b9efcaee252802939bb7c41e3625d609ed1bc0fc16070a79"
T_PIN = "45646f6dd4087b8f6e6b28a002e33e98afe8e37efc450e37ec7806509f72c78b"
VIEWS = range(1, 10)


def sha(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def check(path, digest):
    if sha(path) != digest:
        raise ValueError("Source changed: " + path.name)
    return path


def load(path):
    return json.loads(path.read_bytes())


def encode(data):
    def convert(x):
        if isinstance(x, (np.ndarray, np.generic)):
            return x.tolist()
        raise TypeError(type(x))
    return json.dumps(data, default=convert, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")) + "\n"


def save(name, data):
    path = WORK / name
    if path.parent.resolve() != WORK or path.is_symlink():
        raise ValueError("Unexpected private path")
    payload = encode(data).encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Do not overwrite " + name + "; use a fresh CE_WORK")
    else:
        WORK.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(payload)
    return sha(path)


def pin(files):
    return {file: sha(HERE / file) for file in files}


def write_stage(name, config, result):
    out = save(name + ".json", result)
    digest = save(name + ".seal.json", dict(config=config, result=out))
    print(name, digest, flush=True)
    return digest


def stage(name, config):
    seal = load(WORK / (name + ".seal.json"))
    if seal["config"] != config:
        raise ValueError("Code or inputs changed: " + name)
    return load(check(WORK / (name + ".json"), seal["result"]))


def digest(name):
    return sha(WORK / (name + ".seal.json"))
