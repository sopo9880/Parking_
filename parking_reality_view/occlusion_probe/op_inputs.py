"""OP01 private input vault. No human counts, parking points or target labels are read here."""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "consensus_memory"))
from vault import HOME, OUT as CM, PRIOR as VR, STORE, PINS, read, save, lock, restore, check, sha, load
from localio import encode
from cm_predict import unpack
from op_core import boxes, candidates, np

OUT = Path(os.environ.get("OP_WORK", HOME / "ParkingOcclusionProbe20261217")).resolve()
if OUT.is_relative_to(ROOT.parent) or any((p / ".git").exists() for p in (OUT, *OUT.parents)):
    raise ValueError("Private output must be outside any checkout")
CMPINS = {
    "cm_site": "96c56998ecdd6f0b8053ac03dc13f40151764c439fc1a53d46c2cde66f1e4c6c",
    "cm_epfl": "f58dd3617b70e78f1d05a7ba053ff39874025aa9ab7985d8e7326aef729d8345",
    "selection": "97306c471029dd4ce5652fd15dd872d1c8c25176e5689a620ffa5650fa7d07a9",
    "cm_noise": "83f77d1b7bcc2b154f9559661005cb20b3ccf48add7d4c67389b7290131437c0",
}
RAW = {
    "site": "9692f5a0b6c2f596495a2d21f9984cadbd8ccc0fbf1d074d632386426cbb6e44",
    "public": "b263fec456b17f1450b4a214d0e9a0f564229e9ea434685f7b66d56405c6c83b",
}
DOMAINS = ("site", "epfl", "static", "noise")
SIZES = dict(site=498, epfl=726, static=1679, noise=2772)


def cm(name):
    check(CM / (name+".seal.json"), CMPINS[name])
    return load(name)


def vr(file):
    group = "probe" if file == "nested" else "vr"
    seal = read(check(VR / (group+".seal.json"), PINS[group]))
    key = file + ".json"
    return read(check(VR / key, seal["outputs"][key]))


def config(subject):
    sources = [HERE / file for file in ("op_core.py", "op_inputs.py", "op_predict.py", "PROTOCOL_ko.md")]
    sources += [ROOT / f for f in (
        "consensus_memory/vault.py", "consensus_memory/cm_predict.py", "consensus_memory/memory.py",
        "consensus_memory/perturb.py", "visibility_rescue/fusion.py", "evidence_bridge/causal.py",
        "parking_detector/direct.py", "parking_detector/settings_local.py", "parking_detector/capture.py")]
    from direct import RF_MANIFEST
    from settings_local import RF_DIR
    for name, expected in RF_MANIFEST.items():
        check(RF_DIR / name, expected)
    return dict(domain=subject, code={str(p.relative_to(ROOT).as_posix()):sha(p) for p in sources},
                parents=CMPINS, inputs=RAW, earlier={k:PINS[k] for k in ("probe", "vr")},
                weights=RF_MANIFEST, model="C960", classes=[3,4,6,8], views=4, threshold=.25)


def cases(subject):
    """Generate actual interventions only for proposed locations; keep the whole denominator."""
    from capture import batches, files
    from perturb import variants, pictures
    field = subject == "site"
    raw = "site" if field else "public"
    check(files(raw)[-1], RAW[raw])
    if subject == "noise":
        # pictures verifies source bytes + decoded pixels. Keep all negative controls in the denominator.
        sel = cm("selection")
        for meta, row, src in zip(sel, cm("cm_noise"), pictures(sel), strict=True):
            assert all(meta[k] == row[k] for k in ("key", "source", "group"))
            for t, (image, p) in enumerate(zip(variants(src), row["steps"], strict=True)):
                pred = unpack(p)
                d = boxes(pred["D"])
                ads = candidates(d, p["H"], [], [], [])
                yield dict(source=row["source"], group=row["group"], key=row["key"], index=t,
                           base=d, u=pred["U"], offers=ads), image
        return
    moving = subject != "static"
    high = {r["key"]:r for r in cm("cm_"+subject)} if moving else {}
    old = {(r.get("source", subject), r["key"]):r["arms"] for r in vr(subject)}
    pools = vr("nested")
    selected = {(r["source"],r["key"]) for r in cm("selection") if r["group"] != "fresh"}
    assert len(selected) == 60
    for row, images in batches(raw):
        s, key = row["source"], row["key"]
        if (s, key) not in old:
            continue
        v, low = old[s,key], pools[s][key]["L"]
        for j, image in enumerate(images):
            if moving:
                frame = high[key]
                panel = frame["panels"][j]
                cmv = unpack(panel)
                u, d, h = v["U"][j], boxes(cmv["D"]), panel["H"]
                assert cmv["U"] == u
                paired, single = v["J"][j], v["A+"][j]
                meta = dict(grid=frame["grid"], t=frame["t"], scene=frame["scene"])
            else:
                u, d, h = v["S"], boxes(v["S"]), []
                paired, single = v["J"], v["A+"]
                meta = dict(group="selected" if (s,key) in selected else "rest")
            assert all(a[:len(u)] == u for a in (low[j], paired, single))
            ads = candidates(d, h, low[j][len(u):], paired[len(u):], single[len(u):])
            yield dict(source=s, key=key, index=j, base=d, u=u, offers=ads, **meta), image


def sealed(subject):
    path = OUT / (subject + ".json")
    if not restore(OUT / (subject + ".seal.json"), [path], config(subject)):
        raise FileNotFoundError("Missing sealed predictions")
    rows = read(path)
    assert len(rows) == SIZES[subject]
    return rows
