"""Same initialization, crop generator and compute budget for R and D."""
import io
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import argparse

from data_ds import (SEED, TRAIN, HOME, need, fixed, read, put, roster, refs, INIT,
                     INIT_SHA, image, code, sha, sig, chain, dump, META)
import cv2
import numpy as np
from common import environment
import torch
from pyramid import SIDE, targets, Pyramid, criterion

BS = 12
STEPS = 2400
LOG = 200
FILES = ("PROTOCOL_ko.md","data_ds.py","pyramid.py","train_ds.py")


def setup():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    need(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required")


def prepare():
    group = {k:g for k,g in roster().items() if k in TRAIN}
    gt = refs(group)
    cache, counts = {}, {}
    for k in TRAIN:
        items = []
        for uid, row in group[k]["frames"].items():
            blob = fixed(META/row["path"],row["sha"]).read_bytes()
            record = gt[k][uid]
            boxes = np.array([car[:4] for car in record["cars"]],np.float32).reshape(-1,4)
            zone = np.asarray(record["zone"],np.float32)
            boxes[:,2:] += boxes[:,:2]
            zone[2:] += zone[:2]
            centers = (boxes[:,2:]+boxes[:,:2])/2
            usable = ((centers>=zone[:2])&(centers<=zone[2:])).all(1)
            items.append((np.frombuffer(blob,np.uint8),boxes,zone,centers[usable]))
        cache[k] = items
        counts[k] = dict(images=len(items),targets=sum(len(v[3]) for v in items),
                         source=sig(dump(gt[k])))
    return cache, counts


def draw(opts):
    (blob,boxes,zone,available),seed = opts
    rng = np.random.default_rng(int(seed))
    img = cv2.imdecode(blob,cv2.IMREAD_COLOR)
    scale = np.exp(rng.uniform(np.log(.65),np.log(1.9)))
    if len(available) and rng.random()<.8:
        center = available[rng.integers(len(available))]
        origin = center*scale - rng.uniform(.16,.84,2)*SIDE
    else:
        origin = rng.uniform(zone[:2],zone[2:])*scale - SIDE/2
    matrix = np.array([[scale,0.,-origin[0]],[0.,scale,-origin[1]]],np.float32)
    patch = cv2.warpAffine(img,matrix,(SIDE,SIDE),borderValue=(114,114,114))
    adj = np.tile(origin,2)
    bb = boxes*scale-adj
    zz = zone*scale-adj
    if rng.random()<.5:
        patch = patch[:,::-1]
        bb[:,::2] = SIDE-bb[:,2::-2]
        zz[::2] = SIDE-zz[2::-2]
    zz = np.clip(zz,0,SIDE)
    gain = [rng.uniform(.70,1.30),rng.uniform(-.14,.14)]
    return patch[:,:,::-1].copy(), targets(bb, zz), gain


def spec(arm, i, cache):
    rng = np.random.default_rng(np.random.SeedSequence([SEED,i]))
    source = ["cnr" if arm=="D" and j>=BS//2 else "pk" for j in range(BS)]
    items = [(k, int(rng.integers(len(cache[k]))), int(rng.integers(2**32))) for k in source]
    return [(cache[k][j],seed) for k,j,seed in items], sig(dump(items))


def batches(arm, cache, hashes):
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = []
        for i in range(STEPS+2):
            if i < STEPS:
                pack,h = spec(arm,i,cache)
                pending.append([pool.submit(draw,opt) for opt in pack])
                hashes.append(h)
            if i>=2:
                batch = [item.result() for item in pending.pop(0)]
                x,y,g = zip(*batch)
                yield (torch.from_numpy(np.stack(x)).to("cuda",non_blocking=True),
                       torch.from_numpy(np.stack(y)).to("cuda",non_blocking=True),
                       torch.tensor(g,dtype=torch.float32,device="cuda")[:,:,None,None])


def fitted(arm):
    cfg = read(HOME/f"fit-{arm}.json")
    need(cfg["code"]==code(*FILES) and cfg["arm"]==arm and
         cfg["split"]==sha(HOME/"split.json"), "model run changed")
    path = fixed(HOME/f"{arm}.pt",cfg["weights"])
    model = Pyramid()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model.to(device="cuda",memory_format=torch.channels_last).eval()


def train(arm, cache, counts):
    if (HOME/f"fit-{arm}.json").exists():
        fitted(arm)
        print("preserved",arm,flush=True)
        return
    setup()
    torch.cuda.reset_peak_memory_stats()
    init = torch.load(fixed(INIT,INIT_SHA),map_location="cpu",weights_only=True)
    model = Pyramid(init).to(device="cuda",memory_format=torch.channels_last).train()
    trunk = list(model.stem.parameters())+list(model.blocks.parameters())
    head = [p for p in model.parameters() if all(p is not q for q in trunk)]
    peaks = [2.e-4, 1.e-3]
    optimizer = torch.optim.AdamW([{"params":trunk},{"params":head}],weight_decay=.01,fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer,peaks,total_steps=STEPS,pct_start=.09,
                                                   div_factor=15, final_div_factor=10,cycle_momentum=False)
    timings, losses, hashes = [],[],[]
    rolling = torch.zeros(3,device="cuda")
    t0 = perf_counter()
    for i,(x,y,gain) in enumerate(batches(arm,cache,hashes),1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out = model(x,gain)
        cost, parts = criterion(out,y)
        cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step()
        schedule.step()
        rolling += parts
        if i % LOG == 0:
            values = (rolling/LOG).cpu().tolist()
            rolling.zero_()
            need(np.isfinite(values).all() and values[2]>0, "failed learning")
            losses.append(values)
            timings.append(round(perf_counter()-t0,3))
            print(arm,i,"cls,giou,pos",np.round(values,4),timings[-1],flush=True)
    need(len(hashes)==STEPS, "missing samples")
    binary = io.BytesIO()
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},binary)
    checkpoint = put(arm+".pt",binary.getvalue())
    put("fit-"+arm+".json",dict(arm=arm, seed=SEED, batch=BS,steps=STEPS,log_stride=LOG,
        step_seconds_cumulative=timings,loss_cls_giou_positive=losses,
        params=sum(p.numel() for p in model.parameters()),peak_mb=torch.cuda.max_memory_allocated()/2**20,
        env=environment(),code=code(*FILES),split=sha(HOME/"split.json"),weights=checkpoint,
        used={k:counts[k] for k in (TRAIN if arm=="D" else ["pk"])},samples=chain(hashes),init=INIT_SHA))
    print("saved",arm,checkpoint,flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("arm",nargs="+",choices=["D","R"])
    parsed = arg.parse_args()
    setup()
    data, info = prepare()
    print("prepared",info,flush=True)
    for arm in parsed.arm:
        train(arm,data,info)
