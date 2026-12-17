"""Run development first; test labels load only after all prediction seals."""
import argparse
from data_ds import (TEST, HOME, put, roster, refs, read, sha, sig, dump, code, need, fixed)
from predict_ds import predict, frozen
from evaluate_ds import score
from judge import ARMS, blocks, decisions, learn

FILES = ("layer.py","evaluate_ds.py","judge.py","run_ds.py")


def calibrate():
    predict("dev")
    packets = frozen("dev")
    part = roster()["dev"]
    ref = refs({"dev":part})["dev"]
    grids, chosen = {},{}
    for arm in ("R","D"):
        grid = []
        for i in range(1,19):
            cut = i/20
            z = score(part,ref,packets,arm,cut,False)["total"]
            grid.append(dict(cut=cut,**{k:z[k] for k in
                  ["gt","correct","added_ok","added","hit","pred","neither","pairs","skip"]}))
        grids[arm] = grid
        chosen[arm] = learn(grid)
        print(arm,chosen[arm],grid[0]["neither"],flush=True)
    put("calibration.json", dict(code=code(*FILES),dev=sha(HOME/"dev-seal.json"),
        reference=sig(dump(ref)),grids=grids,chosen=chosen))


def config():
    cfg = read(HOME/"calibration.json")
    need(cfg["dev"] == sha(HOME/"dev-seal.json") and cfg["code"]==code(*FILES),
         "calibration changed")
    need(all(learn(grid) == cfg["chosen"][arm] for arm,grid in cfg["grids"].items()),
         "selection changed")
    return dict(H=None,D=cfg["chosen"]["D"]["cut"],R=cfg["chosen"]["R"]["cut"])


def evaluate():
    cuts = config()
    packets = frozen("test")
    selected = {k:p for k,p in roster().items() if k in TEST}
    labels = refs(selected)
    counts = {}
    for k in TEST:
        part = selected[k]
        counts[k] = {}
        for arm in ARMS:
            counts[k][arm] = score(part,labels[k],packets,arm,cuts[arm])
            t = counts[k][arm]["total"]
            print(k,arm,t["hit"],t["pred"],t["neither"],flush=True)
    h = put("counts.json", dict(code=code(*FILES),cuts=cuts,seal=sha(HOME/"test-seal.json"),
            references={k:sig(dump(v)) for k,v in labels.items()},data=counts))
    intervals = {k:blocks(counts[k]) for k in ("V","S")}
    results = decisions(counts,intervals)
    put("results.json",dict(counts=h,**results))
    print("A",results["A"],"B",results["B"]["safe"],"/",results["B"]["n"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task",choices=("dev","predict","score"))
    task = p.parse_args().task
    if task=="dev":
        calibrate()
    elif task=="predict":
        config()
        predict("test")
    else:
        evaluate()
