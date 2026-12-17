"""Train the camera crossover with unchanged D recipe under a separate private root."""
import os
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(os.environ["DS_STORE"]).resolve()
os.environ["DS_STORE"] = str(ROOT/"odd")
from data_ds import (code, HOME, le, read, fixed, sha, put, image, need, chain, EVEN, CNR)
from common import sample
from train_ds import setup, prepare, train


def crossover():
    setup()
    need(HOME == ROOT/"odd", "use separate storage")
    old = read(ROOT/"split.json")
    prior = read(fixed(ROOT/"split-private.json",old["private"]))
    dates = sorted({a["day"] for a in prior["cnr"]["frames"].values()})
    raw = le.original("test")
    eligible = sorted((r for r in raw["frames"].values() if r["cam"] in CNR
                     and r["cam"] not in EVEN and r["day"] in dates),
                     key=lambda r:(r["cam"],r["day"],r["sec"],r["uid"]))
    n = len(prior["cnr"]["frames"])
    need(len(eligible)==928 and n==731 and len(dates)==10, "crossover pool")
    frames = sample(eligible,n)
    for field in ("uid","sha","pixel"):
        seen = {x[field] for group in prior.values() for x in group["frames"].values()}
        cur = {v[field] for v in frames}
        need(len(cur)==n and not seen & cur, "overlap")
    def check(r):
        image(r)
        return r["pixel"]
    with ThreadPoolExecutor(4) as pool:
        proof = chain(pool.map(check,frames))
    train_set = dict(pk=prior["pk"],cnr=dict(frames={str(v["uid"]):v for v in frames},pairs=[]))
    private = put("split-private.json",train_set,True)
    put("split.json",dict(code=old["code"],parent=sha(ROOT/"split.json"),private=private,
        extra_code=code("odd_ds.py","CROSSOVER_ko.md"),decoded=proof,
        pool=len(eligible),selected=len(frames),cameras=dict(Counter(v["cam"] for v in frames)),
        days=len(dates),alias="O uses the unchanged D function in a separate directory"))
    data, summary = prepare()
    print("O",summary,flush=True)
    train("D",data,summary)
    current, original = read(HOME/"fit-D.json"),read(ROOT/"fit-D.json")
    for key in ("samples","seed","batch","steps","init","params","code"):
        need(current[key]==original[key], "control mismatch:"+key)
    need(current["used"]["pk"]==original["used"]["pk"], "changed PK")
    put("odd.json",dict(arm="O",run=current,split=read(HOME/"split.json"),
                         control=sha(ROOT/"fit-D.json"),draws_agree=True))


if __name__=="__main__":
    crossover()
