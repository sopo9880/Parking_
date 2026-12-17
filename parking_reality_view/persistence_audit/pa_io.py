"""Local-only observation I/O. No public reports are written from here."""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"occlusion_probe"))
from op_inputs import OUT as OP, HOME, STORE, RAW, check, read, save, sha, lock, restore, np
from op_replay import sealed
from settings_local import pixel_id, pixels, cv

WORK = Path(os.environ.get("PA_WORK", HOME / "ParkingPersistenceAudit20261217")).resolve()
if WORK.is_relative_to(ROOT.parent) or any((f / ".git").exists() for f in (WORK, *WORK.parents)):
    raise ValueError("Private work belongs outside a checkout")
os.environ["YOLO_CONFIG_DIR"] = str(WORK / "settings")
cv.setNumThreads(1)

PINS = dict(site="ee3cfee05f92c2c559fc65ea65d240d0aba78fbd3c8ad63bb0bcc02d033a35b3",
            epfl="6190e847fee20cb36b81e668f2f8e41eb08d4fa361e34921d8d6b7b5934ed044",
            transfer="7ec27a72d7b346cc836f775599a8961530d01e192ca15fa7002d146918003f91")


def history(subject):
    check(OP / (subject+".seal.json"), PINS[subject])
    return sealed(subject)


def raw_frames(subject):
    """Verify bytes including the manifest, then decode only the target panels."""
    from capture import files
    site = subject == "site"
    name = "site" if site else "public"
    src, meta, _, seal = files(name)
    stamp = read(check(seal, RAW[name]))
    rows = read(check(meta, stamp["manifest"]))
    with check(src, stamp["inputs"]).open("rb") as f:
        for v in rows:
            if v["source"] != subject:
                continue
            f.seek(v["offset"])
            b = f.read(v["length"])
            if site:
                group = np.frombuffer(b, np.uint8).reshape(3, 486, 864, 3)
                assert [pixel_id(x) for x in group] == v["pixel"]
            else:
                from hashlib import sha256
                assert sha256(b).hexdigest() == v["sha"]
                group = [pixels(b)]
                assert pixel_id(group[0]) == v["pixel"]
            for j, im in enumerate(group):
                assert list(im.shape[1::-1]) == v["size"]
                yield (v["key"], j), im


def raw_cfg():
    from perturb import WEIGHTS, SPLIT
    import pklot
    from direct import YOLO_PARAMS, VEHICLES
    check(pklot.SPLIT_LOCK, SPLIT)
    weight, pin = WEIGHTS["B_NMS"]
    check(weight, pin)
    check(OP/"transfer.seal.json", PINS["transfer"])
    files = [HERE/f for f in ("PROTOCOL_ko.md", "pa_io.py", "pa_fresh.py")]
    files += [ROOT/f for f in ("occlusion_probe/op_transfer.py", "parking_detector/pklot.py",
                               "parking_detector/direct.py", "parking_detector/scale_predict.py",
                               "parking_detector/settings_local.py")]
    from hashlib import sha256
    return dict(model=pin, split=SPLIT, parent=PINS["transfer"], classes=VEHICLES, params=YOLO_PARAMS,
                code={f.name:sha256(f.read_text(encoding="utf-8").encode()).hexdigest() for f in files})


def fresh():
    if not restore(WORK/"fresh.seal.json", [WORK/"fresh.json"], raw_cfg()):
        raise FileNotFoundError("Run pa_fresh.py first")
    r = read(WORK/"fresh.json")
    assert len(r) == 432
    return r


def run_cfg(subject):
    upstream = sha(WORK/"fresh.seal.json") if subject=="fresh" else PINS[subject]
    code = {f:sha(HERE/f) for f in ("pa_core.py", "pa_io.py", "pa_predict.py", "PROTOCOL_ko.md")}
    return dict(subject=subject, upstream=upstream, code=code)


def predicted(subject):
    if not restore(WORK/(subject+".seal.json"), [WORK/(subject+".json")], run_cfg(subject)):
        raise FileNotFoundError("No frozen PA01 prediction")
    return read(WORK/(subject+".json"))
