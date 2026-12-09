"""Fuse sealed interval signals without reading historical truth labels."""
import argparse
import hashlib
import json
from pathlib import Path

from field import save

RULE=json.loads(Path(__file__).with_name("protocol.json").read_bytes())
KEYS="ABCDEF"


def read(p):
    return json.loads(p.read_bytes())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def unambiguous(cameras,minimum=1):
    chosen=[x for x in cameras if x is not None]
    if len(chosen)>=minimum and len(set(chosen))==1:
        return chosen[0]
    return None


def run(a):
    motion=a.root/"motion"/"bins.json"
    masks=a.root/"masks"/"intervals.json"
    raw=read(motion)
    seg=read(masks)
    sealed=[]
    counts={k:a.seed for k in KEYS}
    for low,high,s in zip(raw["2"],raw["10"],seg,strict=True):
        t=low["tick_2hz"]
        if t!=high["tick_2hz"] or t!=s["tick_2hz"]:
            raise ValueError("Sample clocks differ")
        def view_flags(x):
            return [any(cam[j] for cam in x["active"]) for j in range(3)]
        uv={k:v for k,v in zip("ABC",view_flags(high),strict=True)}
        direction={k:None for k in "ABC"}
        cameras=s["camera"]
        for k in "DE":
            uv[k]=any(c[k+"_active"] for c in cameras)
            direction[k]=unambiguous([c[k] for c in cameras])
        agrees=[c["E"] if sum(b)>=2 else None for c,b in zip(cameras,high["active"],strict=True)]
        direction["F"]=unambiguous(agrees,RULE["fusion"]["minimum_same_direction_camera"])
        uv["F"]=sum(n>=2 for n in (sum(x) for x in high["active"]))>=2 or direction["F"] is not None
        for k in KEYS:
            counts[k]+=direction[k] or 0
        sealed.append({"tick_2hz":t,"active":uv,"sign":direction,"experimental_count":dict(counts),
            "2hz_abc":dict(zip("ABC",view_flags(low),strict=True)),
            "pixel_motion_strength":sum(z[0]+z[2] for z in high["signal_means"]),
            "raw_motion_camera_active":high["active"],"mask_camera_area":cameras})
    assert len(sealed)==123
    path=a.root/"sealed.json"
    save(path,sealed)
    save(a.root/"seal.json",{"sha256":sha(path),"motion_bins_sha256":sha(motion),"mask_intervals_sha256":sha(masks),
        "input_seed":a.seed,"operational_counting_authorized":False,
        "scope":"A/B/C do not produce a sign. D/E/F sign is a visual occupancy-area proxy, not verified vehicle identity or crossing. Counts are illustrative integration of signed proposals, not operational."})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed",type=int)
    p.add_argument("root",type=Path)
    run(p.parse_args())
