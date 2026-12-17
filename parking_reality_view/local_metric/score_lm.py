"""Only scoring here joins two instants by identity and reveals later body direction."""
import argparse,gc,sys
from predict_lm import (offline,DEV,TEST,MAPS,MOTION,READ,views,pins,check_scene,file,
                        setup,stream,first_view,load_scene,fingerprint,read,write,store,REPORT,np)
from metric import map_points
from measure import reference,measure
from decision import all_results


def windows(raw,t,p,c,tr):
    new=~np.isfinite(raw.x[0,:,0])
    # A 5 Hz sequence, 2 s between endpoints, first ten seconds excluded.
    ticks=np.arange(50,len(raw.x)-10,10)
    a,b=raw.x[ticks],raw.x[ticks+10]
    true=np.linalg.norm(b-a,axis=2)
    r,k=np.nonzero(true>=1.)
    start=ticks[r]
    table=np.full(raw.x.shape[:2],-1,np.int32)
    table[t,c]=np.arange(len(t))
    if np.count_nonzero(table>=0)!=len(t):
        raise ValueError("ambiguous observation")
    l,h=table[start,k],table[start+10,k]
    seen=(l>=0)&(h>=0)
    lo,hi=l[seen],h[seen]
    dx=np.abs(p[hi]-p[lo])
    base=new[k]
    keep=base[seen]
    d=true[r,k][seen]
    same=tr[lo]==tr[hi]
    masks={"new":keep,"initial":~keep,"linked":keep&same,
           "near":keep&(d<3),"medium":keep&(d>=3)&(d<10),"far":keep&(d>=10),
           "horizontal":keep&(dx[:,0]>=dx[:,1]),"vertical":keep&(dx[:,0]<dx[:,1])}
    fixed=np.arange(raw.moving_pool,raw.x.shape[1])
    x=table[ticks[:,None],fixed[None,:]]
    y=table[(ticks+10)[:,None],fixed[None,:]]
    avail=(x>=0)&(y>=0)
    stat=(p[x[avail]],p[y[avail]])
    info=dict(opportunities=int(base.sum()),eligible=int(keep.sum()),same=int((same&keep).sum()),
              tracks=int(len(np.unique(k[base&seen]))),static=len(stat[0]))
    return p[lo],p[hi],d,masks,stat,info


def count(error,good,sub,hist=False):
    ok=sub&good
    q=error[ok]
    item=dict(n=int(sub.sum()),finite=int(ok.sum()),hit=int((q<=.2).sum()),
              tight=int((q<=.1).sum()),large=int((q>.5).sum()))
    if hist:
        # 0.5 percentage point bins; the last bin includes all errors >= 100%.
        z=np.floor(np.minimum(q*200,200)).astype(int)
        k,n=np.unique(z,return_counts=True)
        item["hist"]={str(x):int(y) for x,y in zip(k,n)}
    return item


def points(h,pack):
    x,y,d,masks,stat,info=pack
    a=map_points(h,x)
    b=map_points(h,y)
    rel=np.linalg.norm(b-a,axis=1)/d
    valid=np.isfinite(rel)
    err=np.abs(rel-1.)
    stats={k:count(err,valid,v,k=="new") for k,v in masks.items()}
    fixed=np.linalg.norm(map_points(h,stat[0])-map_points(h,stat[1]),axis=1)
    stats["static"]=dict(n=len(fixed),finite=int(np.isfinite(fixed).sum()),
                         large=int((fixed>=.8).sum()))
    return stats


def motion(labels,n,t,c,tr,y):
    mat=y.reshape(len(t),-1)
    labels_by_col=tuple(a+"_"+b for a in MOTION for b in READ)
    full=measure(labels,n,t,c,tr,mat,methods=labels_by_col)
    keep=("n","tracks","links","switches","observations","rev","covered")
    result={k:full[k] for k in keep}
    result["methods"]={k:{a:f[a] for a in ("hit","pred","strict_hits","mixed","unknown",
          "missed_observations","false_forward","withheld","suppressed","samples","fp_class")}
          for k,f in full["findings"].items()}
    return result


def run(stage):
    sys.addaudithook(offline)
    seal=read(REPORT/f"{stage}-seal.json")
    if seal["code"]!=pins() or seal["phase"]!=stage:
        raise ValueError("code mismatch")
    out={}
    for i in (DEV if stage=="dev" else TEST):
        item=seal["scenes"][str(i)]
        if check_scene(i)!=item["raw"]:
            raise ValueError("source")
        raw=load_scene(i)
        q=first_view(i,raw)
        labels,n,pin=reference(i)
        if pin!=item["raw"]:
            raise ValueError("reference changed")
        group={}
        for view in views(i):
            meta=item["views"][view]
            t,p,c=stream(raw,i,view)
            _,panels=setup(raw,q,i,view)
            with np.load(file(i,view),allow_pickle=False) as data:
                h,tr,y=data["h"],data["tr"],data["y"]
            if (fingerprint(h,tr,y)!=meta["output"] or
                fingerprint(t,p,*panels.values())!=meta["input"]):
                raise ValueError("unsealed")
            pack=windows(raw,t,p,c,tr)
            estimates={m:points(H,pack) for m,H in zip(MAPS,h,strict=True)}
            group[view]={"scope":pack[-1],"distances":estimates,"behavior":motion(labels,n,t,c,tr,y)}
            print("scored",i,view,pack[-1]["eligible"],flush=True)
        out[str(i)]=group
        del raw,labels
        gc.collect()
    write(store()/f"{stage}-counts.json",out)
    report=all_results(out,stage)
    write(store()/f"{stage}-results.json",report)
    print(stage,report.get("decision"))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("dev","test"))
    run(ap.parse_args().stage)
