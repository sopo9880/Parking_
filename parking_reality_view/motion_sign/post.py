"""Exploratory decomposition of locked proposals; not a second decision rule."""
from collections import Counter
from blind import (sys, np, TEST, METHODS, guard, REPORT,
                   arm_data, load_scene, fingerprint, locator, read, store, write)
from audit import require, by_frame
from measure import events, match, true_events


def explain():
    lock=read(REPORT/"test-seal.json")
    counts=read(REPORT/"test-counts.json")
    changed=Counter()
    detail={m:{name:Counter() for name in ("miss","extra","ambiguous","extras_no_reverse_or_forward")}
            for m in ("M","T")}
    for i in TEST:
        source=load_scene(i)
        t,p,col,methods=arm_data(source,i,"N")
        with np.load(locator(i,"N"),allow_pickle=False) as cache:
            tr,y=cache["tr"],cache["sign"]
        pin=lock["records"][str(i)]["arms"]["N"]
        require(pin["input"]==fingerprint(t,p) and pin["output"]==fingerprint(tr,y),"pin")
        labels,n,center=by_frame(i)
        ref=true_events(labels)
        # Identify whether ID changes involve mobile sources, without releasing individual records.
        order=np.argsort(tr,kind="stable")
        pair=np.flatnonzero((np.diff(tr[order])==0)&(np.diff(col[order])!=0))
        require(len(pair)==counts[str(i)]["N"]["switches"],"switch count")
        a=col[order[pair]]
        b=col[order[pair+1]]
        fixed=(a>=n)&(b>=n)
        changed["pairs_in_scenes"]+=len(set(zip(np.minimum(a,b),np.maximum(a,b))))
        changed["both_static"]+=int(fixed.sum())
        changed["one_or_more_mobile_sources"]+=int((~fixed).sum())
        changed["same_static_centers"]+=int((source.x[0,a[fixed]]==source.x[0,b[fixed]]).all(1).sum())
        speed=np.full(center.shape[:2],np.nan)
        speed[1:-1]=np.linalg.norm(center[2:]-center[:-2],axis=-1)/.4
        for m,notes in detail.items():
            neg=y[:,methods.index(m)]==-1
            prop=events(t,tr,col,neg)
            best,overlap=match(ref,prop)
            require(len(best)==counts[str(i)]["N"]["findings"][m]["hit"],"target")
            for row in np.flatnonzero(neg&(labels[t,col]==3)):
                v=speed[t[row],col[row]]
                notes["ambiguous"]["unavailable" if not np.isfinite(v) else
                                   ("below_speed" if v<.4 else "off_axis")]+=1
            for j,(_,u) in enumerate(prop):
                if j in best.values():
                    continue
                yref={int(labels[q]) for q in u}
                if np.any(overlap[:,j]>=.3):
                    kind="competition"
                elif np.any(overlap[:,j]>0):
                    kind="weak_overlap"
                elif -1 in yref:
                    kind="below_minimum_episode"
                else:
                    kind="no_reverse"
                notes["extra"][kind]+=1
                if -1 not in yref and 1 not in yref:
                    group="all_ambiguous" if yref=={3} else ("all_still" if yref=={0} else "mixed")
                    notes["extras_no_reverse_or_forward"][group]+=1
            reverse_cells=set(zip(t[neg],col[neg]))
            for h,(_,u) in enumerate(ref):
                if h in best:
                    continue
                if np.any(overlap[h]>=.3):
                    kind="competition"
                elif np.any(overlap[h]>0):
                    kind="weak_overlap"
                elif u&reverse_cells:
                    kind="partial_points_only"
                else:
                    kind="no_reverse_points"
                notes["miss"][kind]+=1
        print(i,"recounted",flush=True)
    return {"post_hoc":True,"identity_changes":changed,"errors":detail}


if __name__=="__main__":
    sys.addaudithook(guard)
    result=explain()
    write(store()/"post.json",result)
    print(result)
