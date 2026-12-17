"""Exploratory count-only switch ceiling. Reads labels explicitly; not an executable estimator."""
import json
from localio import TEMP, TEMP_SHA, check, read, np
import sequence
from score_series import references, ARMS


def ceiling():
    y = references()[0]
    assert y.shape == (124, 3)
    source = read(check(TEMP / "seal.json", TEMP_SHA))["site"]
    data = {a: [] for a in ARMS}
    keys = []
    for row in sequence.results("site"):
        if row["grid"] is not None and row["grid"] % 20 == 0:
            keys.append(row["key"])
            for a in ARMS:
                data[a].append([len(p) for p in row[a]])
    assert len(keys) == len(set(keys)) == len(y)
    for model in ("A", "I", "B_NMS"):
        seen = []
        file = check(TEMP / (model+"-site-private.jsonl"), source[model]["outputs"])
        for line in file.read_bytes().splitlines():
            row = json.loads(line)
            if row["grid"] is None or row["grid"] % 20:
                continue
            seen.append(row["key"])
            for m in ("S", "U", "W"):
                counts = [len(p) for p in row[m]]
                if model == "B_NMS" and m != "W":
                    assert counts == data[m][len(seen)-1]
                else:
                    data.setdefault(model+"_"+m, []).append(counts)
        assert keys == seen
    assert len(data) == 12
    out = {}
    for k, methods in (("EB01", list(ARMS)), ("extended", sorted(data))):
        delta = np.asarray([data[m] for m in methods])-y[None, ...]
        any_exact = (delta == 0).any(axis=0)
        unanimous_low = (delta < 0).all(axis=0)
        unanimous_high = (delta > 0).all(axis=0)
        out[k] = dict(arms=methods, exact_possible=any_exact.sum(axis=0),
                      all_low=unanimous_low.sum(axis=0), all_high=unanimous_high.sum(axis=0),
                      absolute_floor=abs(delta).min(axis=0).sum(axis=0),
                      triple_panel_switch=any_exact.all(axis=1).sum(),
                      triple_one_choice=(delta == 0).all(axis=2).any(axis=0).sum())
    return out
