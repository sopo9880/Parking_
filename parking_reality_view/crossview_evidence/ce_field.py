"""Detector-free CE01 site timing test. Fit, seal and holdout are separate stages."""
from ce_io import (np, sys, SITE, FIELD, PA, BOXES, WORK, load, check, pin,
                   stage, digest, write_stage)
from itertools import combinations
from change import intensity, centered, propose, support
import cv2

cv2.setNumThreads(1)
RATES = (2, 5)
PAIRS = tuple(combinations(range(3), 2))
PARTS = ("PROTOCOL_ko.md", "ce_io.py", "ce_field.py", "change.py")
FIT = ((0, 295), (295, 590))
TEST = (650, 1230)


def config():
    return dict(code=pin(PARTS), inputs=FIELD, reference_boxes=BOXES)


def source():
    for k, h in FIELD.items():
        check(SITE / k, h)
    meta = load(SITE / "capture.json")
    assert meta["camera_keys"] == ["top_left", "bottom_left", "bottom_right"]
    with (SITE / "detections.jsonl").open(encoding="utf8") as f:
        # No box coordinates or predictions participate in fitting.
        ticks = np.asarray([int(line.split(",", 1)[0].lstrip("[ ")) for line in f])
    assert np.array_equal(ticks, [t for t in range(12301) if t % 2 == 0 or t % 5 == 0])
    grid = np.load(SITE / "gray.npy", mmap_mode="r", allow_pickle=False)
    assert grid.shape == (len(ticks), 3, 122, 216) == (7381, 3, 122, 216)
    return grid, ticks


def patches(img):
    f = cv2.resize(intensity(img), (96, 48), interpolation=cv2.INTER_AREA)
    return f.reshape(6, 8, 8, 12).transpose(0, 2, 1, 3).reshape(48, 96)


def timeline(grid, ticks, interval):
    """One-second differences strictly inside [lo, hi), same grid for both rates."""
    lo, hi = interval
    samples = np.flatnonzero((ticks >= lo*10) & (ticks < hi*10))
    assert len(samples) == 6*(hi-lo)
    memory, moments, d = {}, [], []
    for idx in samples:
        t = int(ticks[idx])
        row = np.array([patches(x) for x in grid[idx]])
        if t-10 in memory:
            moments.append(t)
            d.append(np.mean(abs(row - memory.pop(t-10)), axis=2))
        memory[t] = row
    moments, d = np.array(moments), np.array(d)
    result = {}
    for f in RATES:
        use = moments % (10//f) == 0
        assert np.array_equal(moments[use], np.arange((lo+1)*10, hi*10, 10//f))
        result[f] = d[use]
    return result


def align(seq, fps, cameras, lag):
    if not (-2*fps <= lag <= 2*fps):
        raise ValueError("Lag out of range")
    a, b = cameras
    idx = np.arange(max(0, -lag), len(seq)-max(0, lag))
    return seq[idx, a], seq[idx+lag, b], (idx + fps)//(20*fps)


def choose(blocks, fps, cameras):
    family, nominations = [], []
    for lag in range(-2*fps, 2*fps+1):
        windows = [align(seq, fps, cameras, lag) for seq in blocks]
        pairs, audit = propose(windows)
        value = (len(pairs), sum(p["s"] for p in pairs), -abs(lag), -lag)
        nominations.append((value, lag, pairs))
        family.append(dict(lag=lag, **audit))
    _, lag, kept = max(nominations, key=lambda t: t[0])
    return dict(lag=lag if kept else None, links=kept, family=family)


def validate(hold, fps, cameras, choice):
    """Exact circular-shift reference of the maximum over all fixed edges."""
    lag = choice["lag"]
    if lag is None:
        return []
    left, right, ids = align(hold, fps, cameras, lag)
    x, u = centered(left)
    y, v = centered(right)
    n = len(left)
    shifts = np.arange(12*fps, n-12*fps+1, fps)
    if not len(shifts):
        raise ValueError("Holdout is shorter than the exclusion band")
    links = choice["links"]
    i = np.array([r["i"] for r in links])
    j = np.array([r["j"] for r in links])
    spectra = np.conj(np.fft.rfft(x[:, i], axis=0))*np.fft.rfft(y[:, j], axis=0)
    cross = np.fft.irfft(spectra, n=n, axis=0)
    assert np.allclose(cross[0], (x[:, i]*y[:, j]).sum(axis=0), atol=1.e-9)
    largest = cross[shifts].max(axis=1)
    out = []
    for a, b, value in zip(i, j, cross[0], strict=True):
        p = (1 + int((largest >= value-1.e-10).sum())) / (1+len(shifts))
        nblocks = support(u[:, a], v[:, b], ids)
        out.append(dict(i=int(a), j=int(b), s=float(value), blocks=nblocks, shifts=len(shifts),
                        p=p, adjusted=min(1., 6*p), ok=bool(value >= .30 and nblocks >= 5 and 6*p <= .05)))
    return out


def stable(fits, scores):
    sets = [{(r["i"], r["j"]) for r in scores[f] if r["ok"]} for f in RATES]
    lags = [fits[f]["lag"]/f for f in RATES if fits[f]["lag"] is not None]
    common = len(sets[0] & sets[1])
    stable_lag = len(lags) == 2 and abs(lags[0]-lags[1]) <= .5
    return dict(common=common, consistent_lag=stable_lag, candidate=common >= 3 and stable_lag)


def trial():
    cfg = config()
    if (WORK / "field.seal.json").exists():
        stage("field", cfg)
        print("Previous field fit verified")
        return
    data = source()
    train = [timeline(*data, t) for t in FIT]
    family = {}
    for a, b in PAIRS:
        family[f"{a+1}{b+1}"] = {str(f): choose([w[f] for w in train], f, (a, b)) for f in RATES}
    write_stage("field", cfg, family)


def verify():
    cfg = config()
    family = stage("field", cfg)
    hcfg = dict(fit=digest("field"), **cfg)
    if (WORK / "hold.seal.json").exists():
        stage("hold", hcfg)
        print("Previous holdout verified")
        return
    data = source()
    held = timeline(*data, TEST)
    report = {}
    for a, b in PAIRS:
        name = f"{a+1}{b+1}"
        fits = {f: family[name][str(f)] for f in RATES}
        scores = {f: validate(held[f], f, (a, b), fits[f]) for f in RATES}
        report[name] = dict(decision=stable(fits, scores), scores={str(f): scores[f] for f in RATES})
    records = load(check(PA / "temporal/site.json", BOXES))
    assert len(records) == 498
    estimates = []
    for r in records:
        b = np.array(r["arms"]["R"]).reshape(-1, 6)
        assert np.isfinite(b).all()
        estimates.append(dict(key=r["key"], tick=r["tick"], index=r["index"], grid=r["grid"],
                              main=r["main"], count=len(b), boxes=b[:, :4],
                              centers=(b[:, :2]+b[:, 2:4])/2))
    write_stage("hold", hcfg, dict(choices=report, boxes=estimates, deductions=0))


def controls():
    """Signal-level stress: different cell indices, common global pulse and delayed change."""
    report = {}
    for f in RATES:
        rng = np.random.default_rng(1729+f)
        out = {}
        for truth in (1, -1, None):
            sequences = []
            for n in (294, 294, 579):
                values = rng.uniform(0, .015, size=(n*f, 2, 48))
                values += rng.uniform(0, .1, size=(n*f, 1, 1))
                for i in range(6):
                    mask = rng.random(n) < .22
                    pulses = np.repeat(mask*rng.uniform(.15, .55, n), f)
                    values[:, 0, i] += pulses
                    target = (np.roll(pulses, truth*f) if truth is not None
                              else np.repeat((rng.random(n)<.22)*rng.uniform(.15, .55, n), f))
                    values[:, 1, 20-i] += .7*target
                sequences.append(values)
            fit = choose(sequences[:2], f, (0, 1))
            seen = validate(sequences[2], f, (0, 1), fit)
            out[str(truth)] = dict(selected=None if fit["lag"] is None else fit["lag"]/f,
                                   fit=len(fit["links"]), passed=sum(x["ok"] for x in seen),
                                   recovery=sum(x["ok"] and x["i"] < 6 and x["j"] == 20-x["i"]
                                                for x in seen) if truth is not None else 0)
        report[str(f)] = out
    return report


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("fit", "hold", "control"):
        raise ValueError("Select fit, hold or control")
    if sys.argv[1] == "fit":
        trial()
    elif sys.argv[1] == "hold":
        verify()
    else:
        print(controls())
