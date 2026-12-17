"""Explore a prespecified dual-source layer on reserved photos without changing A or B."""
from collections import Counter
import argparse
import numpy as np
from data_ds import (HOME,CNR,le,need,read,fixed,sha,sig,dump,put,code,image,roster,banks,le_hash)
from layer import rects, independent, additions
from judge import metrics

CODES = ("companion.py","COMPANION_ko.md","evaluate_ds.py","layer.py","judge.py",
         "audit_ds.py","cross_score.py","pyramid.py")
SUPER = {"M":"D","N":"O"}


def merge(primary,other,base):
    """Primary is an already scored, cut, xyxy array. No IDs or annotations."""
    p = additions(base,primary)
    extra = additions(np.vstack([base,p]),other)
    return np.vstack((p,extra)),len(p)


def reserve():
    data=roster()
    odd=read(fixed(HOME/"odd/split-private.json",read(HOME/"odd/odd.json")["split"]["private"]))
    days={a["day"] for a in data["dev"]["frames"].values()}
    source=le.original("test")
    frames={k:v for k,v in source["frames"].items() if v["cam"] in CNR[::2] and v["day"] in days}
    pairs=[[str(a),str(b)] for a,b,*_ in source["pairs"] if str(a) in frames and str(b) in frames]
    used=list(data.values())+[odd["cnr"]]
    for k in ("pixel","uid","sha"):
        prior={v[k] for p in used for v in p["frames"].values()}
        held={v[k] for v in frames.values()}
        need(len(held)==len(frames)==279 and not prior&held,"overlap in reserve")
    need(len(pairs)==264 and len(days)==3,"reserved set")
    return dict(frames=frames,pairs=pairs)


def load():
    m=read(HOME/"w-seal.json")
    need(m["code"]==code(*CODES) and m["cross"]==sha(HOME/"cross-counts.json"),"changed formula")
    test=read(fixed(HOME/"w-input-private.json",m["source"]))
    need(test==reserve(),"held source")
    return test,read(fixed(HOME/"w-private.json",m["predictions"]))


def freeze():
    if (HOME/"w-seal.json").is_file():
        load()
        return
    import torch
    from train_ds import setup,fitted
    from pyramid import Pyramid,candidates
    setup()
    part=reserve()
    baseline=banks({"dev":part})  # LE01 diagnostic ledger, no access to W labels
    net=fitted("D")
    proof=read(HOME/"odd/odd.json")
    path=fixed(HOME/"odd/D.pt",proof["run"]["weights"])
    odd=Pyramid()
    odd.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    odd=odd.to(device="cuda",memory_format=torch.channels_last).eval()
    out={}
    for row in part["frames"].values():
        img=image(row)[1]
        i,h=baseline[row["pixel"]]
        item=dict(I=i,H=h)
        for tag,model in [("D",net),("O",odd)]:
            item[tag]=candidates(model,img).tolist()
        for arm,base in SUPER.items():
            proposed,n=merge(independent(item[base],.5),rects(h),rects(i))
            item[arm]=proposed.tolist()
            item[arm+"_first"]=n
        out[row["pixel"]]=item
    need(len(out)==279,"incomplete")
    put("w-seal.json",dict(code=code(*CODES),cross=sha(HOME/"cross-counts.json"),
        predictions=put("w-private.json",out,True),source=put("w-input-private.json",part,True),
        images=len(out),pairs=len(part["pairs"]),days=3,cameras=dict(Counter(
            r["cam"] for r in part["frames"].values())),parent=sha(HOME/"odd/odd.json")))
    print("sealed",len(out),len(part["pairs"]))


def mix_stats(part,ref,packets,tag,t):
    from audit_ds import frame,ratios,join,xy
    counts=Counter(pred_first=0,hit_first=0,pred_H=0,hit_H=0,pred_mixed=0,hit_mixed=0)
    sides={}
    def separate(a,b):
        return b[~((ratios(b,a)>=.35)|(ratios(b,a,True)>=.7)).any(1)]
    for key,row in part["frames"].items():
        p=packets[row["pixel"]]
        i,h=xy(p["I"]),xy(p["H"])
        v=xy([b[:4] for b in p[SUPER[tag]] if b[4]>=.5])
        one=separate(i,v)
        two=separate(np.vstack((one,i)),h)
        need(np.vstack((one,two)).tolist()==p[tag] and len(one)==p[tag+"_first"],"layer disagreement")
        sides[key]=(frame(dict(I=p["I"],H=p[tag]),ref[key],"H",None)[0],len(one))
    for x,y in part["pairs"]:
        a,na=sides[x]
        b,nb=sides[y]
        if not (a.valid and b.valid):
            continue
        for j,i in join(b.cands,a.cands,.3).items():
            if i not in a.clip or j not in b.clip:
                continue
            kind="first" if i<na and j<nb else "H" if i>=na and j>=nb else "mixed"
            counts["pred_"+kind]+=1
            counts["hit_"+kind]+=int(i in a.bound and a.bound[i]==b.bound.get(j))
    for label in ("pred","hit"):
        need(sum(counts[label+"_"+s] for s in ("first","H","mixed"))==t[label],"missed link")
    return counts


def verdict(all_rows):
    decisions={}
    for key,primary in SUPER.items():
        def q(arm):
            return metrics(all_rows[arm]["total"])["link"]
        def daily(t):
            return 2*t["hit"]/(t["neither"]+t["pred"]) if t["neither"]+t["pred"] else None
        stats=q(key)
        changes={}
        for arm in ("H",primary):
            days=[]
            for a,b in zip(all_rows[key]["days"],all_rows[arm]["days"],strict=True):
                days.append(daily(a)-daily(b) if daily(a) is not None and daily(b) is not None else None)
            changes[arm]=dict(f1=stats["f1"]-q(arm)["f1"],days=days)
        safe=0
        enough=0
        for cam,values in all_rows[key]["cameras"].items():
            events=metrics(values)
            for z in ("in","out"):
                safe+=int(events[z]["safe"])
                enough+=int(events[z]["enough"])
        decisions[key]=dict(gains=changes,safe=safe,enough=enough,passed=(
            stats["possible"]>=100 and (stats["precision"] or 0)>=.7 and
            all(c["f1"]>=.03 for c in changes.values())))
    return decisions


def assess():
    from cross_score import replay
    from audit_ds import TRACE
    from evaluate_ds import score
    import json,tarfile
    part,pack=load()
    refdata=read(fixed(le.LAB/"test-reference-private.json",le_hash("test")))
    ref={k:refdata[k] for k in part["frames"]}
    for cam in sorted({r["cam"] for r in part["frames"].values()}):
        wanted={int(k) for k,r in part["frames"].items() if r["cam"]==cam}
        with tarfile.open(fixed(le.archive(cam),read(le.PRIOR/"split.json")["hash"][cam])) as tf:
            item,=[v for v in tf if v.isfile() and v.name.endswith(".json")]
            raw=json.load(tf.extractfile(item))
        rows={r["id"]:dict(zone=r["annotationsRectangle"],cars=[]) for r in raw["images"] if r["id"] in wanted}
        for obj in raw["annotations"]:
            if obj["image_id"] in wanted:
                rows[obj["image_id"]]["cars"].append([*obj["bbox"],obj.get("car_id"),obj["area"]])
        need(all(rows[k]==ref[str(k)] for k in wanted),"raw label disagreement")
    results={}
    sources={}
    solved={}
    for method in ("H","D","O","M","N"):
        # M and N already contain only the added layer; the I exclusion is idempotent.
        cut=.5 if method in ("D","O") else None
        row=score(part,ref,pack,method,cut)
        data=pack
        name=method
        if method in SUPER:
            data={h:{"I":p["I"],"H":p[method]} for h,p in pack.items()}
            name="H"
            sources[method]=mix_stats(part,ref,pack,method,row["total"])
        solved[method]=replay(part,ref,data,name,cut,row)[0]
        results[method]=row
        print(method,row["total"]["hit"],row["total"]["pred"],row["total"]["neither"])
    gains={}
    for m,p in SUPER.items():
        union=solved[p]|solved["H"]
        gains[m]=dict(either=len(union),kept=len(solved[m]&union),lost=len(union-solved[m]),
                      new=len(solved[m]-union),both=len(solved[p]&solved["H"]))
    outcome=verdict(results)
    put("companion.json",dict(seal=sha(HOME/"w-seal.json"),data=results,decisions=outcome,
        reference=sig(dump(ref)),sources=sources,overlap=gains,audit=TRACE,
        labels=sum(len(t["cars"]) for t in ref.values()),discrepancies=0))
    print(outcome,sources,TRACE)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("freeze","score"))
    if cli.parse_args().stage=="freeze":
        freeze()
    else:
        assess()
