"""Compare the 0.25 portion of each 0.05 output with the already frozen primary detections."""
from collections import defaultdict, Counter
from common import WORK, consume, read, save
from fusion import boxes, match, np
from probe import high


def run():
    data = {}
    for method in ("B_NMS", "A", "I"):
        consume("low_" + method)
        old = high(method)
        new = read(WORK / ("low_" + method + ".json"))
        stats = defaultdict(Counter)
        for category, rows in new.items():
            group = "pk" if category in ("pucpr", "ufpr04", "ufpr05") else category
            for key, batch in rows.items():
                for before, after in zip(old[category][key], batch, strict=True):
                    x, z = boxes(before), boxes(after)
                    y = z[z[:, 4] >= .25]
                    a = len(match(x, y, .50)[0])
                    stats[group].update(n=1, changed=int(not np.array_equal(x, y)),
                                        changed_size=int(len(x) != len(y)),
                                        prior=len(x), filtered=len(y),
                                        prior_unmatched=len(x)-a, filtered_unmatched=len(y)-a,
                                        became_empty=int(bool(len(x)) and not len(z)))
        assert sum(v["n"] for v in stats.values()) == 3263
        data[method] = {k: dict(v) for k, v in stats.items()}
        print(method, [(k, v["changed"], v["changed_size"], v["prior_unmatched"],
                        v["filtered_unmatched"], v["became_empty"]) for k, v in stats.items()])
    save(WORK / "threshold_control.json", data, True)


if __name__ == "__main__":
    run()
