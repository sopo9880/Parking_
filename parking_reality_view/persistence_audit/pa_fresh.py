"""PA01-F: disjoint source-day blocks. No target annotations or annotation ROIs in inference."""
from collections import defaultdict, Counter
from hashlib import sha256
from itertools import zip_longest
from pa_io import OP, WORK, PINS, pixel_id, pixels, check, read, save, lock, restore, raw_cfg
from op_transfer import prior, FIELDS, pklot, PK, images


def since_midnight(r):
    hh, mm, ss = r["time"]
    return 3600*hh + 60*mm + ss


def rank(v):
    return sha256(("PA01-F/"+str(v)).encode()).digest()


def earlier():
    stamp = read(check(OP/"transfer.seal.json", PINS["transfer"]))
    r = prior() + read(check(OP/"hold.json", stamp["outputs"]["hold.json"]))
    assert len(r) == 1728
    return r


def choose():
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
            if count == 24:
                break
        assert count == 24
    assert len(out) == 432
    return out


def run():
    path, stamp = WORK/"fresh.json", WORK/"fresh.seal.json"
    cfg = raw_cfg()
    if restore(stamp,[path],cfg):
        print("Existing independent predictions verified, skipping")
        return
    rows = choose()
    print("Exclusive images:", len(rows), "days:",len({(r["source"],r["day"]) for r in rows}),
          "max gap:",max(r["gap"] for r in rows),flush=True)
    import torch
    import ultralytics
    from scale_predict import detector
    torch.set_num_threads(2)
    with torch.inference_mode():
        net, spec = detector("B_NMS")
        assert spec["sha"] == cfg["model"]
        for i, (r, im) in enumerate(zip(rows, images(rows), strict=True), 1):
            result, = net.predict(im, classes=cfg["classes"], **cfg["params"])
            assert net.predictor.model.fp16 and not net.predictor.model.end2end
            r["base"] = result.boxes.data.cpu().numpy().astype(float)
            if not i % 72:
                print("Predicted", i, flush=True)
    save(path, rows)
    lock(stamp, [path], cfg, counts=Counter(r["source"] for r in rows),
         torch=str(torch.__version__), ultralytics=ultralytics.__version__)
    print("Fresh pre-score stream closed", flush=True)


if __name__ == "__main__":
    run()
