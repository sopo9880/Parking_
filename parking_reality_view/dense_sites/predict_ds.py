"""Write pixel-only predictions first. No labels or windows are consulted here."""
import argparse
from time import perf_counter

from data_ds import (TEST, HOME, roster, banks, image, put, need, code, read, sha, fixed)
import numpy as np
from train_ds import setup, fitted
from pyramid import candidates
import torch

FILES = ("data_ds.py","pyramid.py","train_ds.py","predict_ds.py")
GROUPS = dict(dev=("dev",), test=TEST)


def version(mode):
    spec = dict(split=sha(HOME/"split.json"),code=code(*FILES),
                fit={k:sha(HOME/f"fit-{k}.json") for k in ("D","R")})
    if mode=="test":
        spec["dev"] = sha(HOME/"calibration.json")
    return spec


def frozen(mode):
    stamp = read(HOME/f"{mode}-seal.json")
    need(stamp["recipe"] == version(mode), "changed settings")
    data = read(fixed(HOME/f"{mode}-private.json", stamp["private"]))
    need(len(data) == stamp["images"], "incomplete prediction")
    return data


def predict(mode):
    if (HOME/f"{mode}-seal.json").exists():
        frozen(mode)
        print("reused",mode)
        return
    setup()
    config = version(mode)
    models = {k:fitted(k) for k in ("D","R")}
    torch.cuda.reset_peak_memory_stats()
    selected = {k:p for k,p in roster().items() if k in GROUPS[mode]}
    prior = banks(selected)
    stamp = {}
    packets, first = {}, {}
    for key, group in selected.items():
        times = {"D":[], "R":[]}
        counts = dict.fromkeys(("I","H","D","R"),0)
        for j, row in enumerate(group["frames"].values(),1):
            blob = image(row)[1]
            px = row["pixel"]
            need(px not in packets, "duplicate")
            i,h = prior[px]
            pack = dict(I=i,H=h)
            for k,model in models.items():
                torch.cuda.synchronize()
                t0 = perf_counter()
                result = candidates(model,blob)
                torch.cuda.synchronize()
                times[k].append((perf_counter()-t0)*1000)
                need(np.isfinite(result).all(), "invalid output")
                pack[k] = result.tolist()
            for k,vals in pack.items():
                counts[k] += len(vals)
            packets[px] = pack
            if j%300==0:
                print(key,j,"of",len(group["frames"]),flush=True)
        stamp[key] = dict(images=j, counts=counts, synchronized_ms={
            k:dict(first=v[0],n=len(v)-1,p50=float(np.median(v[1:])),
                   p95=float(np.percentile(v[1:],95))) for k,v in times.items()})
    proof = put(f"{mode}-private.json", packets, True)
    put(f"{mode}-seal.json",dict(recipe=config,private=proof,images=len(packets),groups=stamp,
                                  peak_mb=torch.cuda.max_memory_allocated()/2**20))
    print("sealed",mode,len(packets),proof,flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode",choices=list(GROUPS))
    predict(ap.parse_args().mode)
