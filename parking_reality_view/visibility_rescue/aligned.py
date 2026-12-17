"""Correct the site-only batch-size nuisance without replacing the initial 0.05 run."""
from collections import Counter
import numpy as np

from common import HERE, WORK, STORE, check, consume, inputs, save, read, restore, lock, sha
from low import SITE, WEIGHTS, YOLO_PARAMS, detector, batches
from fusion import boxes, match
from probe import high
from companion import arms


def produce():
    import torch
    torch.set_num_threads(2)
    consume("vr")
    consume("probe")
    check(STORE / "site-seal.json", SITE)
    for f, h in WEIGHTS.values():
        check(f, h)
    path = WORK / "aligned.json"
    receipt = WORK / "aligned.seal.json"
    params = dict(YOLO_PARAMS, conf=.05)
    config = dict(code=inputs(HERE / "aligned.py", HERE / "low.py", HERE / "companion.py",
                              HERE / "probe.py", HERE / "fusion.py"),
                  prior=sha(WORK / "probe.seal.json"), params=params, batch=3)
    if restore(receipt, [path], config):
        return
    panel_low, comparison = {}, {}
    for name, (_, expected) in WEIGHTS.items():
        out, stats = {}, Counter()
        old = high(name)["site"]
        with torch.inference_mode():
            model, spec = detector(name)
            assert spec["sha"] == expected
            for _ in range(4):
                model.predict([np.zeros((486, 864, 3), np.uint8)]*3, classes=spec["classes"], **params)
            for row, panels in batches("site"):
                assert len(panels) == 3
                result = model.predict(panels, classes=spec["classes"], **params)
                assert model.predictor.model.fp16 and not model.predictor.model.end2end
                pred = [v.boxes.data.cpu().numpy().astype(float) for v in result]
                out[row["key"]] = pred
                for original, z in zip(old[row["key"]], pred, strict=True):
                    x = boxes(original)
                    y = z[z[:, 4] >= .25]
                    a = len(match(x, y)[0])
                    stats.update(n=1, changed=int(not np.array_equal(x, y)),
                                 changed_size=int(len(x) != len(y)), prior_unmatched=len(x)-a,
                                 filtered_unmatched=len(y)-a)
            del result, model
        assert len(out) == 166
        panel_low[name] = out
        comparison[name] = dict(stats)
        print(name, dict(stats), flush=True)
    nested = read(WORK / "nested.json")["site"]
    joint = {}
    for item in read(WORK / "site.json"):
        key = item["key"]
        if key not in nested:
            continue
        outcomes = []
        for u, ls, la, li in zip(item["arms"]["U"], *(p[key] for p in panel_low.values()), strict=True):
            outcomes.append(arms(boxes(u), boxes([]), boxes([]), ls, la, li))
        joint[key] = {s: [out[s] for out in outcomes] for s in ("L", "W")}
    save(path, dict(raw=panel_low, nested=joint))
    lock(receipt, [path], config, comparison=comparison)


def assess():
    from field import chunk
    from score_series import references
    from points import assignments
    report = consume("aligned")
    y, refs, camera, tests = references()
    candidates = read(WORK / "aligned.json")["nested"]
    rows = [r for r in read(WORK / "site.json") if r["key"] in candidates]
    times = [r for r in rows if r["grid"] is not None and r["grid"] % 20 == 0]
    assert len(rows) == 166 and len(times) == len(y) == 124
    baseline = np.asarray([[len(p) for p in r["arms"]["U"]] for r in times])
    out = dict(control=report["comparison"], hold={})
    for arm in ("L", "W"):
        pred = np.asarray([[len(p) for p in candidates[r["key"]][arm]] for r in times])
        hit = n = 0
        for r in rows:
            for p, ts, label in tests.get(r["key"], []):
                assert ts == round(r["t"], 6)
                if label == "OCCUPIED":
                    c = camera[p]
                    b = boxes(candidates[r["key"]][arm][c])[:, :4]/[864, 486, 864, 486]
                    got, _ = assignments(b, refs[str(c+1)]["points"], "bottom20")
                    hit += int(p in got)
                    n += 1
        assert n == 45
        result = chunk(pred[30:], y[30:], baseline[30:])
        result["near20"] = hit
        out["hold"][arm] = result
        print(arm, result["pooled"]["ae"], result["triple"], hit, flush=True)
    save(WORK / "batch_control.json", out, True)


if __name__ == "__main__":
    produce()
    assess()
