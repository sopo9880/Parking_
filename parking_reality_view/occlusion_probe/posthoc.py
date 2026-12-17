"""Exploratory spatial concentration and timing, after P's score. No threshold revision."""
from collections import Counter, defaultdict
import json
from op_replay import sealed
from op_inputs import STORE, OUT, check, read, save
from op_core import np, boxes, iou, match
from score_series import SITE_SHA
from cm_field import RF_SHA


def site():
    rows = sealed("site")
    raw = read(check(STORE/"predictions/C960-site-seal.json",RF_SHA))
    path = check(STORE/"predictions/C960-site-private.jsonl",raw["predictions"])
    other = {r["key"]:r["det"] for r in map(json.loads,path.read_bytes().splitlines())}
    assert len(other) == 166
    truth = np.asarray(read(check(STORE/"field-counts-private.json",SITE_SHA))["truth"],int)[30:]
    picked = [r for r in rows if r["grid"] is not None and r["grid"]>=600 and r["grid"]%20==0]
    assert len(picked)==282
    results = {}
    for name,accept in (("H",lambda v:v["tag"]=="H"),("P",lambda v:v["vote"]["P"]),
                        ("P_nested",lambda v:v["owner"] is not None and v["vote"]["P"])):
        components = defaultdict(list)
        raw_count = np.zeros_like(truth)
        change = np.zeros_like(truth)
        stats = Counter()
        for r in picked:
            j,i = r["grid"]//20-30,r["index"]
            base = boxes(r["base"])
            raw_count[j,i] = len(base)
            ref = boxes(other[r["key"]][i])
            reserved,claimed = match(base,ref)
            free = np.delete(ref,claimed,axis=0)
            offers = [v for v in r["offers"] if accept(v)]
            qs = boxes([v["q"] for v in offers])
            paired,_ = match(qs,free)
            for k,v in enumerate(offers):
                q = np.array(v["q"])
                components[i].append((j,q,base[owner] if (owner := v["owner"]) is not None else None))
                change[j,i]+=1
                stats.update(n=1,full_image_residual=int(k in paired),
                             full_image_distinct=int(owner is not None and owner in reserved and k in paired))
        def ae(d):
            return int(np.abs(raw_count+d-truth).sum())
        credited = np.minimum(np.maximum(truth-raw_count,0),change)
        stats.update(count_help=int(credited.sum()),count_harm=int((change-credited).sum()),ae=ae(change),
                     changes=int(np.count_nonzero(np.diff(change,axis=0))))
        # Peak direct overlap, not transitive clustering or inferred identity.
        output={}
        for threshold in (.30,.50,.70):
            peak, src, gone, run = 0,None,change.copy(),0
            for i,loc in sorted(components.items()):
                arr=boxes([q for _,q,_ in loc])
                close=iou(arr,arr)>=threshold
                index=int(np.argmax(close.sum(axis=1)))
                support=close[index]
                if int(support.sum()) <= peak:
                    continue
                peak=int(support.sum())
                src=i
                reference=loc[index]
                gone=change.copy()
                active=np.zeros(94,int)
                for selected,(t,_,_) in zip(support,loc,strict=True):
                    if selected:
                        gone[t,i]-=1
                        active[t]=1
                run=max(map(len,"".join(str(x) for x in active).split("0")))
            output["iou"+str(round(100*threshold))] = dict(peak=peak,panel=src+1 if src is not None else 0,
                                                          longest=run,ae_without_peak=ae(gone))
            if threshold == .50:
                # Freeze the densest exemplar; count corroboration when the OP01 gate is off too.
                _,q0,p0 = reference
                assert p0 is not None
                target=boxes([p0,q0])
                mark=np.zeros((94,2),int)
                category=0
                baseline=np.zeros(94,int)
                after=np.zeros(94,int)
                alternative=[]
                for r in picked:
                    if r["index"]!=src:
                        continue
                    frame=r["grid"]//20-30
                    ref=boxes(other[r["key"]][src])
                    cur=boxes(r["base"])
                    new=boxes([v["q"] for v in r["offers"] if accept(v)])
                    baseline[frame]=len(match(target,cur)[0])==2
                    after[frame]=len(match(target,np.vstack((cur,new)))[0])==2
                    alternative.append(ref)
                    assigned, hit=match(target,ref)
                    mark[frame,assigned]=1
                    if len(hit)==2 and (ref[hit,5]==3).all():
                        category+=1
                both=np.all(mark,axis=1)
                runs=np.diff(active)!=0
                switched=change.copy()
                switched[:,src] += both.astype(int)-active
                ref_change=switched-change
                cost=np.abs(raw_count+switched-truth)-np.abs(raw_count+change-truth)
                support_counts=[]
                for _,ref_q,ref_p in components[src]:
                    if ref_p is not None and iou(ref_q[None],q0[None])[0,0] >= .50:
                        refs=boxes([ref_p,ref_q])
                        support_counts.append(sum(len(match(refs,t)[0])==2 for t in alternative))
                reading=dict(covered=int(active.sum()), inactive=int((active==0).sum()),
                             baseline_pair=int(baseline.sum()), final_pair=int(after.sum()),
                             baseline_and_off=int(np.sum((baseline==1)&(active==0))),
                             pair_off_and_missing=int(np.sum((active==0)&both&(baseline==0))),
                             baseline_flickers=int(np.count_nonzero(np.diff(baseline))),
                             final_flickers=int(np.count_nonzero(np.diff(after))),
                             full_frame_flickers=int(np.count_nonzero(np.diff(both))),
                             pair_min=min(support_counts), pair_max=max(support_counts),
                             forced_peak_ae=ae(switched), forced_help=int(np.sum(cost < 0)),
                             forced_harm=int(np.sum(cost > 0)), forced_adjustments=int(np.sum(abs(ref_change))),
                             owner=int(mark[:,0].sum()), q=int(mark[:,1].sum()),
                             pair=int(both.sum()), both_cars=category,
                             pair_on=int(np.sum(both & (active!=0))),
                             pair_off=int(np.sum(both & (active==0))),
                             switches=int(runs.sum()),
                             switches_despite_pair=int(np.sum(both[:-1]&both[1:]&runs)),
                             switches_flat_truth=int(np.sum((np.diff(truth[:,src])==0)&runs)))
        results[name]=dict(counts=stats, peaks=output, full_frame=reading)
    return results


if __name__=="__main__":
    out=site()
    save(OUT/"concentration-summary.json",out,True)
    print(out)
