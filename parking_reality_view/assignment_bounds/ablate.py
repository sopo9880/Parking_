"""Post-hoc factorial contrast on frozen C assignments, before three-camera grouping."""
from collections import Counter
from itertools import chain, product
import sys

from ab_store import WORK, code, frozen, load, old_model, pinned, put, sha
from infer import synthetic, road
from trajectories import trace, project, ALIGN
import numpy as np

SCRIPTS = ["ABLATION_ko.md", "ablate.py"]
CELLS = [a+b+c for a,b,c in product("CE", "12", "AM")]


def thresholds(name, views, hz, ticks):
    raw = load(WORK/(name+".json.gz"))
    H = {}
    for k, v in old_model(name)["pairs"].items():
        h = v["train"]["H"]
        if h is not None:
            mat = np.asarray(h)
            H[tuple(map(int,k.split("-")))] = mat, np.linalg.inv(mat)
    paths = [trace(s, hz, ticks) for s in views]
    strict, out = [], []
    for t, row in enumerate(raw["rows"]):
        calls, marks, k = row["calls"], row["marks"], ticks[t]
        assert marks == [p[t][0] for p in paths]
        tight = set()
        for a,i,b,j in calls["C"]:
            p, q = views[a][k][i:i+1], views[b][k][j:j+1]
            h, inv = H[a,b]
            error = max(np.linalg.norm(project(p, h)-q), np.linalg.norm(project(q, inv)-p))
            assert error < .025 + 1e-10
            if error <= ALIGN:
                tight.add((a,i,b,j))
        strict.append(tight)
        variants = {key:[] for key in CELLS}
        for mode in "CE":
            for edge in calls[mode]:
                a,i,b,j = edge
                moving = marks[a][i] == marks[b][j] == "M"
                tight_ok = tuple(edge) in tight
                if mode == "E":
                    for lag in (1,2):
                        ix, jx = paths[a][t][1][lag-1][i], paths[b][t][1][lag-1][j]
                        tight_ok &= (a,ix,b,jx) in strict[t-lag]
                variants[mode+"1A"].append(edge)
                if moving:
                    variants[mode+"1M"].append(edge)
                if tight_ok:
                    variants[mode+"2A"].append(edge)
                    if moving:
                        variants[mode+"2M"].append(edge)
        assert variants["E2M"] == calls["V"]
        out.append(variants)
    return out


def freeze():
    frozen()
    parts = {args[0]: thresholds(*args) for args in chain(synthetic(), [road()])}
    digest = put("factorial.json.gz", parts)
    print(put("factorial-seal.json", dict(original=sha(WORK/"predictions.json"), code=code(SCRIPTS),
                                          records=digest)))


def compare():
    from score import checked_data, targets
    checked_data()
    seal = load(WORK/"factorial-seal.json")
    assert seal["code"] == code(SCRIPTS) and seal["original"] == sha(WORK/"predictions.json")
    tables = load(pinned(WORK/"factorial.json.gz", seal["records"]))
    summary = {typ: {key:Counter(correct=0, wrong=0) for key in CELLS} for typ in ("O","N","road")}
    for name, typ, _, labels, _, _ in targets():
        if typ not in summary:
            continue
        for row, ids in zip(tables[name], labels, strict=True):
            if any(len(set(v)) != len(v) for v in ids):
                continue
            for key, links in row.items():
                hits = sum(ids[a][i] == ids[b][j] for a,i,b,j in links)
                summary[typ][key].update(correct=hits,wrong=len(links)-hits)
    print(put("factorial-score.json",dict(seal=sha(WORK/"factorial-seal.json"), summary=summary)))
    print(summary)


if __name__ == "__main__":
    {"freeze":freeze,"compare":compare}[sys.argv[1]]()
