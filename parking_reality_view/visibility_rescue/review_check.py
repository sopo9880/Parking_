"""Cross-check discrete review intervals and test all 93 nonzero circular time shifts."""
import csv
from common import WORK, ROOT, read, save, consume


def run():
    consume("review")
    sampled = [views for _, views in read(WORK / "review.json")["site"]][600::20]
    with (ROOT.parent / "sample_ground_truth.csv").open(encoding="utf-8-sig") as h:
        target = [tuple(int(row[f"cctv{v}_count"]) for v in (1, 2, 3)) for row in csv.DictReader(h)][30:]
    report = read(WORK / "review_scores.json")["hold"]
    assert len(sampled) == len(target) == 94

    def score(column, shift=0, rotate=0):
        possible = alerts = contained = recovered = forced = 0
        for idx, truth in enumerate(target):
            cover = True
            for c in range(3):
                y, x = truth[c], sampled[idx][c][0]
                on = sampled[(idx-shift) % 94][(c-rotate) % 3][column]
                alerts += on
                good = y == x or (on and y == x+1)
                cover &= bool(good)
                recovered += int(bool(good) and x != y)
                contained += int(bool(good))
                forced += abs(y-(x+on))
            possible += int(cover)
        return dict(reviewed=alerts, covers=contained, correctable=recovered, triple_covered=possible,
                    forced_high_ae=forced)

    results = {}
    for column, arm in ((1, "R"), (2, "V")):
        for suffix, shifted, rotated in (("", 0, 0), ("_shift", 47, 0), ("_panel", 0, 1)):
            row = score(column, shifted, rotated)
            assert all(report[arm+suffix][k] == v for k, v in row.items())
        candidates = [score(column, shift=i) for i in range(1, 94)]
        results[arm] = {}
        for key in ("correctable", "triple_covered"):
            values = sorted(m[key] for m in candidates)
            results[arm][key] = dict(observed=report[arm][key], minimum=values[0], median=values[46],
                                     maximum=values[-1], no_worse=sum(x >= report[arm][key] for x in values))
    save(WORK / "verify_review.json", dict(checks=6, mismatches=0, shifts=93), True)
    save(WORK / "sensitivity.json", results, True)
    print(results)


if __name__ == "__main__":
    run()
