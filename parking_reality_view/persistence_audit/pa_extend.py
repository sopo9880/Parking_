"""PA01-W frozen extension: continue the original schedule without re-detecting F."""
from collections import defaultdict
from hashlib import sha256
from itertools import zip_longest
import os

from pa_io import WORK, HERE, check, lock, restore, read, save, sha, raw_cfg, fresh, pixel_id, pixels
from pa_fresh import earlier, rank, FIELDS, since_midnight, pklot, PK, images
from direct import RF_MANIFEST

os.environ["YOLO_CONFIG_DIR"] = str(WORK/"settings")
PATH = WORK/"w-witness.json"
SEAL = WORK/"w-witness.seal.json"


def config():
    return dict(parent=sha(WORK/"fresh.seal.json"), model=raw_cfg(), rf=RF_MANIFEST,
                code={s:sha(HERE/s) for s in ("pa_extend.py","WITNESS_ko.md")})


def select_more():
    old = earlier()
    known = {k:{r[k] for r in old} for k in FIELDS}
    out = []
    for s in pklot.PK_SOURCES:
        last = max((v["day"] for v in old if v["source"]==s and v.get("split")=="train"), default="")
        groups = defaultdict(list)
        pool = sorted((v for v in pklot.metadata(s)
                       if pklot.day(v)>last and str(v["id"]) not in known["key"]
                       and v["file_name"] not in known["filename"]),
                      key=lambda v:(v["date"], v["time"], v["id"]))
        i = 0
        while i + 6 <= len(pool):
            r = pool[i:i+6]
            if r[0]["date"] == r[-1]["date"] and all(
                0 < since_midnight(b)-since_midnight(a) <= 660 for a,b in zip(r,r[1:])
            ):
                groups[pklot.day(r[0])].append(r)
                i += 6
            else:
                i += 1
        schedule = [sorted(groups[d],key=lambda q:rank((s,q[0]["id"])))
                    for d in sorted(groups,key=lambda d:rank((s,d)))]
        count = 0
        for group in (g for cycle in zip_longest(*schedule) for g in cycle if g):
            chosen = []
            for j, v in enumerate(group):
                raw = (PK/v["file_name"]).read_bytes()
                x = dict(source=s, key=str(v["id"]), filename=v["file_name"], day=pklot.day(v),
                         pixel=pixel_id(pixels(raw)), sha=sha256(raw).hexdigest(), block=count,
                         index=j, gap=since_midnight(v)-since_midnight(group[j-1]) if j else 0)
                if any(x[k] in known[k] for k in FIELDS):
                    break
                chosen.append(x)
            if len(chosen)!=6 or any(len({x[k] for x in chosen})!=6 for k in FIELDS):
                continue
            out.extend(chosen)
            for k in FIELDS:
                known[k].update(x[k] for x in chosen)
            count += 1
            if count == 34:
                break
        assert count == 34
    assert len(out) == 612
    baseline = fresh()
    prev = [r for r in out if r["block"]<24]
    assert prev == [{k:v for k,v in r.items() if k != "base"} for r in baseline]
    return [r for r in out if r["block"]>=24]


def verify():
    if not restore(SEAL,[PATH],config()):
        raise FileNotFoundError("Additional detections missing")
    rows = read(PATH)
    assert len(rows)==612
    return rows


def run():
    cfg = config()
    if restore(SEAL,[PATH],cfg):
        print("Existing PA01-W observations verified; skipping")
        return
    new = select_more()
    prev = fresh()
    assert len(new)==180
    old = earlier()+prev
    for k in FIELDS:
        have = {v[k] for v in new}
        assert len(have)==180 and not have.intersection(v[k] for v in old)
    print("Exclusive extension:",len(new),"panels;",len({(v["source"],v["day"]) for v in new}),
          "days by source",flush=True)
    import torch
    import ultralytics
    from scale_predict import detector
    from direct import RFDirect
    torch.set_num_threads(2)
    spec = cfg["model"]
    with torch.inference_mode():
        model, details = detector("B_NMS")
        assert details["sha"]==spec["model"]
        for r, im in zip(new,images(new),strict=True):
            out, = model.predict(im,classes=spec["classes"],**spec["params"])
            assert model.predictor.model.fp16 and not model.predictor.model.end2end
            r["base"] = out.boxes.data.cpu().numpy().astype(float)
        print("New base detections done; old 432 not re-run",flush=True)
        del model,out
        rf = RFDirect("C960")
        rows = prev+new
        for j,(r,im) in enumerate(zip(rows,images(rows),strict=True),1):
            arr, = rf([im],False)
            r["rf"] = arr[(arr[:,2]>arr[:,0])&(arr[:,3]>arr[:,1])]
            if j%100==0:
                print("RF panel",j,flush=True)
    save(PATH,rows)
    lock(SEAL,[PATH],cfg,panels=len(rows),torch=str(torch.__version__),rf=rf.spec,
         ultralytics=ultralytics.__version__)
    print("Both streams sealed",flush=True)


if __name__ == "__main__":
    run()
