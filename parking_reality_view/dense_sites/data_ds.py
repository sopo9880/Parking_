"""Pinned source rows and output separation. Do not publish private files."""
import os
import sys
from pathlib import Path
from collections import Counter
import json

HERE = Path(__file__).resolve().parent
PUB = HERE.parent / "reports" / "dense-sites"
BASE = "4dfba479725e536efe6451279473faea1a57506c"
SEED = 731729
sys.path.insert(0, str(HERE.parent / "link_evidence"))
import records as le  # imports SR01's offline guard
from records import need, fixed, read, dump, sig, sha, chain
from common import image, CNR, META

HOME = Path(os.environ.get("DS_STORE", le.HOME / "ParkingDenseSites20261217")).resolve()
INIT = Path(os.environ.get("DS_INIT", Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"))
INIT_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
need(not any((p/".git").exists() for p in [HOME, *HOME.parents]), "private store inside Git")
for source in (le.LAB, le.SR, le.META, HERE.parent.parent, INIT.parent):
    need(not (source.is_relative_to(HOME) or HOME.is_relative_to(source)), "overlapping directories")
os.environ["YOLO_CONFIG_DIR"] = str(HOME / "settings")
TRAIN = "pk", "cnr"
TEST = "V", "S", "U"
ALL = *TRAIN, "dev", *TEST
FROM = dict(pk="train", cnr="test", dev="test", V="x", S="x", U="extra")
EVEN = CNR[1::2]


def code(*filenames):
    return {s: sha(HERE/s) for s in filenames}


def put(filename, obj, compact=False):
    target = (HOME / filename).resolve()
    need(target.is_relative_to(HOME), "path guard")
    payload = obj if isinstance(obj, bytes) else dump(obj, not compact)
    if target.exists():
        need(sha(target) == sig(payload), "retaining earlier file " + target.name)
    else:
        target.parent.mkdir(exist_ok=True, parents=True)
        temp = target.with_suffix(".pending-" + str(os.getpid()))
        with temp.open("xb") as f:
            f.write(payload)
        temp.rename(target)
    return sig(payload)


def roster():
    seal = read(HOME/"split.json")
    need(seal["code"] == code("PROTOCOL_ko.md", "data_ds.py"), "changed source recipe")
    return read(fixed(HOME/"split-private.json", seal["private"]))


def le_hash(stage):
    folder = le.REPORT
    if stage == "train":
        return read(folder/"fit-P.json")["training"]["truth"]
    if stage == "test":
        return read(folder/"diagnosis.json")["reference"]
    return read(folder/"counts.json")["private"][stage]["reference"]


def refs(groups):
    """test is LE01 diagnosis, never V/S/U."""
    out = {}
    for stage in sorted({FROM[k] for k in groups}):
        items = read(fixed(le.LAB/f"{stage}-reference-private.json", le_hash(stage)))
        for k, part in groups.items():
            if FROM[k] == stage:
                out[k] = {u: items[u] for u in part["frames"]}
    return out


def banks(groups):
    """Preserve the sealed I and H observations; no fresh detector I or H."""
    I, H = {}, {}
    for stage in sorted({FROM[k] for k in groups}):
        need(stage in ("test", "x", "extra"), "invalid detector stage")
        for pair, boxes in zip(le.pairlist(stage), le.boxes(stage), strict=True):
            for row, pred in zip(pair, boxes, strict=True):
                need(I.setdefault(row["pixel"], pred) == pred, "inconsistent I")
        stem = "transfer-" if stage == "test" else ""
        path = le.LAB/(stem + "H-private.json")
        digest = read(le.REPORT/(stem + ("seal.json" if stem else "H-seal.json")))["private"]
        if not H or stem:
            H.update(read(fixed(path, digest)))
    wanted = {v["pixel"] for part in groups.values() for v in part["frames"].values()}
    return {k: (I[k], H[k]) for k in wanted}


def prepare():
    fixed(INIT, INIT_SHA)
    fixed(le.LAB/"sources.json", sha(le.REPORT/"sources.json"))
    fixed(le.LAB/"base-extra.json", sha(le.REPORT/"base-extra.json"))
    src = {st: le.original(st) for st in set(FROM.values())}
    calendar = sorted({r["day"] for r in src["test"]["frames"].values() if r["cam"] in CNR})
    need(len(calendar) == 13, "calendar")
    def take(k, row):
        if k == "pk":
            return True
        if k in ("cnr", "dev"):
            return row["cam"] in EVEN and ((row["day"] in calendar[:10]) == (k=="cnr"))
        if k == "U":
            return row["cam"] == "ufpr05"
        return row["cam"] in CNR and ((row["cam"] in EVEN) == (k=="S"))

    parts, summary = {}, {}
    seen = {k: set() for k in ["uid", "pixel", "sha"]}
    for k in ALL:
        raw = src[FROM[k]]
        frames = {u:r for u,r in raw["frames"].items() if take(k,r)}
        pairs = [[str(x),str(y)] for x,y,*_ in raw["pairs"] if str(x) in frames and str(y) in frames]
        for x,y in pairs:
            a,b = frames[x],frames[y]
            need(a["cam"] == b["cam"] and a["day"] == b["day"] and a["size"] == b["size"]
                 and 0 < b["sec"]-a["sec"] <= 1860, "invalid pair")
        parts[k] = dict(frames=frames, pairs=pairs)
        for key in seen:
            values = {r[key] for r in frames.values()}
            need(len(values) == len(frames) and not (values & seen[key]), "duplicate: " + key)
            seen[key].update(values)
        days = {r["day"] for r in frames.values()}
        summary[k] = dict(frames=len(frames), pairs=len(pairs), days=len(days),
                          cameras=dict(Counter(r["cam"] for r in frames.values())))
        print(k, summary[k], flush=True)
    def values(names, field):
        return {r[field] for k in names for r in parts[k]["frames"].values()}
    for a,b in [(TRAIN, ("dev",)), ((*TRAIN,"dev"), TEST)]:
        need(not values(a,"day") & values(b,"day"), "date leakage")
    need(not values((*TRAIN,"dev"),"cam") & values(("V","U"),"cam"), "camera leakage")
    need(sum(summary[k]["pairs"] for k in ["V","S"])==1630 and summary["U"]["pairs"]==260,
         "changed evaluation")
    # Re-decode all photographs, even unused training draws. Store no image copy.
    from concurrent.futures import ThreadPoolExecutor
    def check(row):
        image(row)
        return row["pixel"]
    with ThreadPoolExecutor(4) as pool:
        proof = chain(pool.map(check, (v for part in parts.values() for v in part["frames"].values())))
    save = put("split-private.json",parts,True)
    put("split.json", dict(base=BASE, code=code("data_ds.py","PROTOCOL_ko.md"),
                           private=save, counts=summary, no_overlap=list(seen),
                           n=len(seen["uid"]), decoded=proof, init=INIT_SHA,
                           prior={n:sha(le.REPORT/n) for n in ("sources.json","diagnosis.json",
                           "H-seal.json","transfer-seal.json","counts.json","fit-P.json")}))
    print("sealed", save)


if __name__ == "__main__":
    import cv2
    cv2.setNumThreads(1)
    prepare()
