"""Evaluate the additional, pre-sealed scale intervention."""
from units import (sys, np, TEST, ARMS, COLS, scale_code, load_scene, arm_data, where,
                   transform, fingerprint, guard, write, store, read, canonical)
from sources import REPORT
from measure import reference, measure
from judge import aggregate, resamples, quant


def score():
    pins=read(REPORT/"scale-seal.json")
    if pins["code"]!=scale_code():
        raise ValueError("different code")
    rows={}
    for i in TEST:
        raw=load_scene(i)
        y,n,src=reference(i)
        item=pins["records"][str(i)]
        if item["pins"]!=raw.files or item["pins"]!=src:
            raise ValueError("input mismatch")
        cur={}
        last=None
        for mode in ARMS:
            if last!=mode[0]:
                t,xy,col,_=arm_data(raw,i,mode[0])
                last=mode[0]
            x,r=transform(t,xy,mode[1])
            slot=item["arms"][mode]
            with np.load(where(i,mode),allow_pickle=False) as z:
                tr,s=z["tr"],z["sign"]
            if slot["input"]!=fingerprint(t,x) or slot["output"]!=fingerprint(tr,s) or r!=slot["pitch"]:
                raise ValueError("changed arrays")
            cur[mode]=measure(y,n,t,col,tr,s,COLS)
        rows[str(i)]=cur
        print("counted",i,flush=True)
    write(store()/"scale-counts.json",rows)


if __name__=="__main__":
    from scale_math import summarize
    sys.addaudithook(guard)
    score()
    out=summarize(read(store()/"test-counts.json"),read(store()/"scale-counts.json"),
                  read(REPORT/"scale-seal.json"),read(store()/"scale-site.json"))
    write(store()/"scale-results.json",out)
