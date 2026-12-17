"""Post-primary motion stability. Fit nothing; do not open the identity column here."""
from itertools import combinations
from ab_store import WORK, code, frozen, load, old_model, put, sha
from infer import synthetic
from trajectories import align, trace, witness
import numpy as np

STRESS = ("standard", "noise", "lag100", "lag300")
EXTRAS = ["DIAGNOSTIC_ko.md", "stress.py"]


def perturb(scene_index, view, frames):
    rng = np.random.default_rng([1783, scene_index, view])
    return [x + rng.normal(0, 2/864, size=x.shape) for x in frames]


def diagnose(k, name, views, hz, ticks):
    original = load(WORK/(name+".json.gz"))
    model = old_model(name)
    sample = [ticks, ticks, [t-1 for t in ticks[1:]], [t-3 for t in ticks[1:]]]
    result = {method: [] for method in STRESS}
    noisy = [perturb(k, c, seq) for c, seq in enumerate(views)]
    paths = [[trace(s, hz, ts) for s in (noisy if i == 1 else views)]
             for i, ts in enumerate(sample)]
    for t, row in enumerate(original["rows"]):
        if t >= 3:
            result["standard"].extend([t]+edge for edge in row["calls"]["V"])
    for a, b in combinations(range(len(views)), 2):
        h = model["pairs"][f"{a}-{b}"]["train"]["H"]
        for i in range(1, 4):
            group = noisy if i == 1 else views
            offset = int(i > 1)
            points = [{}] * offset + [align(group[a][t], group[b][u], h)
                                     for t, u in zip(ticks[offset:], sample[i], strict=True)]
            for t in range(3, len(ticks)):
                _, v = witness(points, paths[int(i == 1)][a], paths[i][b], t, offset)
                result[STRESS[i]].extend([t, a, x, b, y] for x, y in v)
    return result


def run():
    frozen()
    parts = {}
    for k, params in enumerate(synthetic()):
        name = params[0]
        parts[name] = diagnose(k, *params)
    archive = put("stress.json.gz", parts)
    print("AB01 sensitivity", put("stress-seal.json", dict(code=code(EXTRAS), records=archive,
                                                          original=sha(WORK/"predictions.json"))))


if __name__ == "__main__":
    run()
