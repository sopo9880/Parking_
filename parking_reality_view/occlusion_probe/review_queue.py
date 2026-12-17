"""Optional local follow-up: select blind, complete panel reviews without generating image copies."""
from collections import Counter
from hashlib import sha256
from op_replay import sealed
from op_inputs import OUT, RAW, STORE, check, read, save, np
from op_core import boxes, iou, match
from cm_field import RF_SHA
import json

QUEUE = OUT/"review"
SAMPLE = QUEUE/"private-sample.json"
COLUMNS = ("visible_vehicle_count","all_boxes_xyxy","uncertain_regions","view_complete","notes")


def rank(s):
    return sha256(("OP01-review/"+str(s)).encode()).digest()


def choose():
    # Deliberately avoid the human count series and historic point list.
    rows = [r for r in sealed("site") if r["grid"] is not None and r["grid"]>=600 and r["grid"]%20==0]
    manifest = read(check(STORE/"predictions/C960-site-seal.json",RF_SHA))
    raw = check(STORE/"predictions/C960-site-private.jsonl",manifest["predictions"])
    rf = {x["key"]:x["det"] for x in map(json.loads,raw.read_bytes().splitlines())}
    groups = []
    for i in range(3):
        panels=[r for r in rows if r["index"]==i]
        candidates=[(r,v) for r in panels for v in r["offers"] if v["vote"]["P"]]
        if not candidates:
            continue
        arr=boxes([v["q"] for r,v in candidates])
        near=iou(arr,arr)>=.5
        k=int(near.sum(axis=1).argmax())
        groups.append((int(near[k].sum()),candidates[k],panels))
    n,(exemplar,item),panels=max(groups,key=lambda x:x[0])
    assert n==32 and item["owner"] is not None
    target=boxes([exemplar["base"][item["owner"]],item["q"]])
    panels.sort(key=lambda r:r["grid"])
    assert [p["grid"] for p in panels]==list(range(600,2461,20))
    on,seen=[],[]
    for r in panels:
        q=boxes([v["q"] for v in r["offers"] if v["vote"]["P"]])
        on.append(bool((iou(q,target[1:])>=.5).any()))
        seen.append(len(match(target,boxes(rf[r["key"]][r["index"]]))[0])==2)
    selections={}
    starts=[i for i in range(93) if seen[i] and seen[i+1] and on[i]!=on[i+1]]
    for i in sorted(starts,key=rank):
        if i not in selections and (i+1) not in selections:
            selections[i]=selections[i+1]="switch"
        if len(selections)==12:
            break
    assert len(selections)==12
    for name,select in (("absent",lambda i:not seen[i]),
                        ("on",lambda i:seen[i] and on[i]),
                        ("off",lambda i:seen[i] and not on[i])):
        pool=[i for i in range(94) if i not in selections and select(i)]
        assert len(pool)>=4
        for i in sorted(pool,key=lambda i:rank((name,i)))[:4]:
            selections[i]=name
    data = [dict(sample=index, key=panels[i]["key"], group=selections[i])
            for index,i in enumerate(sorted(selections,key=lambda i:rank(("blind",i))),1)]
    assert len({v["key"] for v in data})==24
    return data


def prepare():
    from capture import files, batches
    rows=choose()
    check(files("site")[-1],RAW["site"])
    wanted={r["key"] for r in rows}
    available=sum(len(images) for meta,images in batches("site") if meta["key"] in wanted)
    assert available==72
    if SAMPLE.exists():
        assert read(SAMPLE)==rows
    else:
        save(SAMPLE,rows,True)
    for reviewer in ("first","second"):
        path=QUEUE/(reviewer+".json")
        # A second run never overwrites a rater's work.
        if not path.exists():
            save(path,[dict(sample=r["sample"], panel=i, **{k:None for k in COLUMNS})
                       for r in rows for i in range(1,4)],True)
        assert [(z["sample"],z["panel"]) for z in read(path)]==[(s,p) for s in range(1,25) for p in range(1,4)]
    print("Blind review queue:",len(rows),"triplets;",available,"panels;",Counter(r["group"] for r in rows))
    print("Two forms ready. The queue is not ground truth. No images exported.")


def preview(sample):
    # Explicit local opt-in only. Escape to close. No model marks, file labels, or recordings.
    if not 1<=sample<=24:
        raise ValueError("Use a review number from 1 through 24")
    import cv2
    from settings_local import pixel_id
    from capture import files
    data=read(SAMPLE)
    item=data[sample-1]
    assert item["sample"]==sample
    src,meta,_,seal=files("site")
    digest=read(check(seal,RAW["site"]))
    row,=[x for x in read(check(meta,digest["manifest"])) if x["key"]==item["key"]]
    with src.open("rb") as f:
        f.seek(row["offset"])
        raw=f.read(row["length"])
    imgs=np.frombuffer(raw,np.uint8).reshape(3,486,864,3)
    assert [pixel_id(x) for x in imgs]==row["pixel"]
    try:
        for j,im in enumerate(imgs):
            title=f"OP01 local review {sample:02d} / view {j+1}"
            cv2.imshow(title,im)
            key=cv2.waitKey(0)
            cv2.destroyWindow(title)
            if key==27:
                break
    finally:
        cv2.destroyAllWindows()


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("--view",type=int)
    args=cli.parse_args()
    prepare() if args.view is None else preview(args.view)
