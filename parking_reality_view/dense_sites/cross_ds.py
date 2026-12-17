"""Same images, switched training cameras, original vs a single magnified read."""
from collections import Counter
import argparse
from time import perf_counter
from data_ds import (HERE, HOME, image, roster, read, need, sha, put, fixed, code)
import cv2
import numpy as np

KEYS = ("V","S")
ARMS = ("D","O","D75","O75","H")
CASES = ("seen","held","seen75","held75","H")
FILES = ("CROSSOVER_ko.md","odd_ds.py","cross_ds.py")


def conditions():
    return dict(source=sha(HOME/"test-seal.json"),odd=sha(HOME/"odd/odd.json"),
                code=code(*FILES),parent=sha(HOME/"counts.json"))


def locked():
    seal = read(HOME/"cross-seal.json")
    need(seal["conditions"]==conditions(),"changed crossover")
    extension = read(fixed(HOME/"cross-private.json",seal["private"]))
    base = read(fixed(HOME/"test-private.json",read(HOME/"test-seal.json")["private"]))
    need(len(extension)==1729, "missing crossover")
    return {h:{**base[h],**r} for h,r in extension.items()}


def variant(case, split):
    if case=="H":
        return case
    seen = case.startswith("seen")
    return ("D" if seen==(split=="S") else "O")+("75" if case.endswith("75") else "")


def run():
    if (HOME/"cross-seal.json").exists():
        locked()
        return
    import torch
    from train_ds import setup, fitted
    from pyramid import Pyramid,candidates
    setup()
    stamp = conditions()
    proof = read(HOME/"odd/odd.json")
    need(proof["draws_agree"] and proof["control"]==sha(HOME/"fit-D.json"),"bad controls")
    path = fixed(HOME/"odd/D.pt",proof["run"]["weights"])
    D = fitted("D")
    O = Pyramid()
    O.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    O = O.to(device="cuda",memory_format=torch.channels_last).eval()
    groups = roster()
    times = {"O":[],"D75":[],"O75":[]}
    packets = {}
    counts = Counter()
    torch.cuda.reset_peak_memory_stats()
    for stage in KEYS:
        for row in groups[stage]["frames"].values():
            img = image(row)[1]
            h,w = img.shape[:2]
            need((w,h)==(1000,750),"unexpected source size")
            wide = cv2.resize(img,(1750,1313),interpolation=cv2.INTER_LINEAR)
            scale = np.array([w/1750,h/1313]*2)
            entry = {}
            for name,model,x in (("O",O,img),("D75",D,wide),("O75",O,wide)):
                torch.cuda.synchronize()
                t = perf_counter()
                boxes = candidates(model,x)
                if name.endswith("75"):
                    boxes[:,:4] *= scale
                torch.cuda.synchronize()
                times[name].append((perf_counter()-t)*1000)
                need(np.isfinite(boxes).all(), "nonfinite")
                entry[name] = boxes.tolist()
                counts[name] += len(boxes)
            packets[row["pixel"]] = entry
            if len(packets)%250 == 0:
                print("new readings",len(packets),flush=True)
    need(len(packets)==1729,"coverage")
    put("cross-seal.json",dict(conditions=stamp,images=len(packets),proposals=counts,
         private=put("cross-private.json",packets,True),native=[1000,750],expanded=[1750,1313],
         synchronized_ms={k:dict(first=v[0],p50=float(np.median(v[1:])),p95=float(
             np.percentile(v[1:],95)),n=len(v)-1) for k,v in times.items()},
         peak_mb=torch.cuda.max_memory_allocated()/2**20))
    print("sealed",counts)


if __name__=="__main__":
    run()
