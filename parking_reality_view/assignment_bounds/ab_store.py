"""Read-only pins and exclusive, local-only stage outputs for AB01."""
from hashlib import file_digest, sha256
from pathlib import Path
import gzip
import json
import os
import sys

if not __debug__:
    raise RuntimeError("Run without -O")

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent / "reports/assignment-bounds"
OLD = HERE.parent / "reports/clock-geometry/metrics"
HOME = Path(os.getenv("AB_HOME", os.getenv("LOCALAPPDATA", Path.home()))).resolve()
WORK = Path(os.getenv("AB_WORK", HOME/"ParkingAssignmentBounds20261217")).resolve()
if WORK.is_relative_to(HERE.parents[1]) or any((p/".git").exists() for p in (WORK, *WORK.parents)):
    raise ValueError("Use a private output folder outside every repository")
CLOCK = HOME/"ParkingClockGeometry"
SYN = HOME/"ParkingTemporalOverlap/public/synthehicle.gt"
ROAD = CLOCK/"public-rhd/boxes"
DLP = HOME/"ParkingBlindLayout"
SITE = HOME/"ParkingMovingCount/aisle/detections.jsonl"
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")


def offline(event, args):
    if event == "socket.connect":
        raise PermissionError("Offline AB01 experiment")


sys.addaudithook(offline)
SOURCES = {
    "synth": "69afbe5838a0e96228286ee2ca3152e1319243e59e759c7ab93aae3a3d946fc7",
    "road": "bc6bb7926c84e700d53784bda9909a4764b7ba70e1cacdc440463540816017c7",
    "projection": "7bf6d17d596d5f949e6b76c2688e2f301d8b90dd01b0746175b3145baefd32c3",
    "site": "df84022e7703be7794b47c08ab5c9c46444d2e2c1909081b5786beb0d4d4a9f0",
    "public-seal.json": "3eed5c418e4c80073a16cecfd226a7b3f1974b841d957fda8edb492e64664c2c",
    "road-seal.json": "d537f7e023b8d61d24054a239f69a0063b46f846210b6b752089704f0c991596"
}
CODE = ["PROTOCOL_ko.md", "ab_store.py", "constraints.py", "trajectories.py", "infer.py"]


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def normalize(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def pinned(file, digest, git_text=False):
    if (normalize if git_text else sha)(file) != digest:
        raise ValueError("Input changed: " + file.name)
    return file


def source(which):
    paths = dict(synth=SYN, road=ROAD, projection=DLP/"anonymous.json.gz", site=SITE)
    return pinned(paths[which], SOURCES[which])


def code(names=CODE):
    return {n: normalize(HERE/n) for n in names}


def load(file):
    with (gzip.open if file.name.endswith(".gz") else open)(file, "rb") as f:
        return json.load(f)


def put(name, value):
    """Never overwrite a private ledger, even after an interrupted run."""
    f = WORK/name
    if f.parent.resolve() != WORK or f.is_symlink():
        raise ValueError(name)
    payload = (json.dumps(value, separators=(",", ":"), allow_nan=False)+"\n").encode()
    if name.endswith(".gz"):
        payload = gzip.compress(payload, compresslevel=3, mtime=0)
    WORK.mkdir(exist_ok=True, parents=True)
    if f.exists():
        if payload != f.read_bytes():
            raise FileExistsError("Use a fresh AB_WORK folder")
    else:
        with f.open("xb") as out:
            out.write(payload)
    return sha(f)


def old_model(name):
    key = "road-seal.json" if name == "RoundaboutHD" else "public-seal.json"
    manifest = load(pinned(OLD/key, SOURCES[key], True))
    f = name+".json"
    return load(pinned(CLOCK/"pairs-private"/f, manifest["digests"][f]))


def frozen():
    data = load(WORK/"predictions.json")
    assert data["code"] == code() and data["sources"] == SOURCES
    assert len(data["parts"]) == 38
    for name, digest in data["parts"].items():
        pinned(WORK/name, digest)
    return data
