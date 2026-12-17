"""CM01: private data stays outside git. No network in any inference or scoring process."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORT = ROOT / "reports" / "consensus-memory"
VR = ROOT / "visibility_rescue"
sys.path.insert(0, str(VR))
from common import HOME, TEMP, TEMP_SHA, STORE, WORK as PRIOR, read, save, sha, check, restore, lock, consume

OUT = Path(os.environ.get("CM_WORK", HOME / "ParkingConsensusMemory20261217")).resolve()
if OUT.is_relative_to(ROOT.parent) or any((p / ".git").exists() for p in [OUT, *OUT.parents]):
    raise ValueError("Use an external, private workspace")
PINS = {
    "vr":"800122bdea662123393b4bd4fde7cbd6b9c0856b08f652fa5d1b3cc4c56f5026",
    "probe":"28ac98dc80efb30ce2949ecc602692552727fcd075cab527600637101502fa6d",
    "pk":"a1c8024491b0bf20299127377b0d48be51bbdf1f1bbcc96923533a7c04453e9a",
}
MODELS = ("B_NMS", "A", "I")


def parents(*names):
    for name in names:
        check(PRIOR / (name+".seal.json"), PINS[name])
        consume(name)
    return {name:PINS[name] for name in names}


def code(*files):
    return {f:sha(HERE/f) for f in ("PROTOCOL_ko.md", "vault.py", *files)}


def verify(name):
    doc = read(OUT / f"{name}.seal.json")
    for file, digest in doc["config"]["code"].items():
        check(HERE / file, digest)
    for file, digest in doc["outputs"].items():
        check(OUT / file, digest)
    return doc


def dump(name, cfg, payload, **stats):
    path, seal = OUT / (name+".json"), OUT / (name+".seal.json")
    if seal.exists():
        raise FileExistsError(seal.name)
    save(path, payload)
    return lock(seal, [path], cfg, **stats)


def ready(name, cfg):
    return restore(OUT / (name+".seal.json"), [OUT / (name+".json")], cfg)


def load(name):
    verify(name)
    return read(OUT / (name+".json"))
