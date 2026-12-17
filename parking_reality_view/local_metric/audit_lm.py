"""Independent frame graph, endpoint join, projective math and matching.
The upstream simulation and the frozen estimated arrays are shared, not re-fit.
"""
import itertools,sys,gc
from collections import Counter
from predict_lm import (offline,DEV,TEST,MAPS,MOTION,READ,views,pins,check_scene,file,
                        setup,stream,first_view,load_scene,fingerprint,read,write,store,REPORT,np)
from audit import by_frame,cardinality,partition,require


def transform(h,p):
    u=np.column_stack((p,np.ones(len(p))))@h.T
    out=np.full((len(u),2),np.nan)
    keep=u[:,2]>.12
    out[keep]=u[keep,:2]/u[keep,2:]
    return out


def displacement(a,b):
    return np.hypot(a[:,0]-b[:,0],a[:,1]-b[:,1])


def join(center,t,p,c,tr,n,meta):
    fresh=set(np.flatnonzero(~np.isfinite(center[0,:,0])).tolist())
    # Independently calculate opportunities using the frame membership reconstruction.
    opportunities=0
    for j in range(50,len(center)-10,10):
        dist=displacement(center[j],center[j+10])
        opportunities+=sum(int(z) in fresh for z in np.nonzero(dist>=1)[0])
    require(opportunities==meta["opportunities"],"pre-missing opportunity")
    # Join by sorted identities and time, no dense time-by-identity index.
    key=c.astype(np.int64)*(len(center)+11)+t
    order=np.argsort(key)
    ordered=key[order]
    require((np.diff(ordered)>0).all(),"duplicate")
    a=np.flatnonzero((t>=50)&(t%10==0)&(t+10<len(center)))
    b=order[np.minimum(len(order)-1,np.searchsorted(ordered,key[a]+10))]
    sel=key[a]+10==key[b]
    a,b=a[sel],b[sel]
    fixed=c[a]>=n
    stationary=(p[a[fixed]],p[b[fixed]])
    a,b=a[~fixed],b[~fixed]
    dist=displacement(center[t[a],c[a]],center[t[b],c[b]])
    keep=dist>=1
    a,b,d=a[keep],b[keep],dist[keep]
    novel=np.isin(c[a],list(fresh))
    linked=(tr[a]==tr[b])&novel
    require(novel.sum()==meta["eligible"] and linked.sum()==meta["same"],"visibility")
    require(len(set(c[a[novel]]))==meta["tracks"],"objects")
    horizontal=np.abs(p[a,0]-p[b,0])>=np.abs(p[a,1]-p[b,1])
    masks=dict(new=novel,initial=~novel,linked=linked,near=novel&(d<3),
               medium=novel&(d>=3)&(d<10),far=novel&(d>=10),
               horizontal=novel&horizontal,vertical=novel&~horizontal)
    return p[a],p[b],d,masks,stationary


def check_metric(H,pack,counts):
    a,b,d,masks,still=pack
    out=displacement(transform(H,a),transform(H,b))
    valid=np.isfinite(out)
    e=np.abs(out-d)
    for k,sel in masks.items():
        active=valid&sel
        expect=counts[k]
        got=dict(n=int(sel.sum()),finite=int(active.sum()),hit=int(((e<=.2*d)&active).sum()),
                 tight=int(((e<=.1*d)&active).sum()),large=int(((e>.5*d)&active).sum()))
        if k=="new":
            got["hist"]=dict(Counter(str(min(int(z),200)) for z in 200*e[active]/d[active]))
        require(got==expect,("distance field",k))
    fixed=displacement(transform(H,still[0]),transform(H,still[1]))
    require(counts["static"]==dict(n=len(fixed),finite=int(np.isfinite(fixed).sum()),
                                  large=int((fixed>=.8).sum())),"stationary")


def check_actions(ref,labels,t,c,tr,y,behavior):
    require(len(ref)==behavior["n"],"reverse episodes")
    require(len(np.unique(tr.astype(np.int64)*(len(labels)+1)+t))==len(t),"one at a time")
    require(len(np.unique(tr))==behavior["tracks"],"tracks")
    for i,key in enumerate(MOTION):
        for j,method in enumerate(READ):
            target=behavior["methods"][key+"_"+method]
            neg=y[:,i,j]==-1
            proposed=partition(t,tr,c,neg)
            require(len(proposed)==target["pred"],"proposal")
            require(cardinality(ref,proposed,3,10)==target["hit"],"matching")
            require(cardinality(ref,proposed,1,2)==target["strict_hits"],"strict")
            require(int((y[:,i,j]==2).sum())==target["unknown"],"abstention")
            require(int((labels[t[neg],c[neg]]==3).sum())==target["samples"]["ambiguous"],"turns")


def check_boot(counts,summary):
    sample=np.array(list(itertools.product(range(3),repeat=6)))
    sample[:,3:]+=3
    data=[[counts[str(i)][view] for view in ("N","B","C")] for i in TEST]
    def fraction(label,action=False):
        if action:
            def row(x):
                y=x["behavior"]
                z=y["methods"][label]
                return 2*z["hit"],z["pred"]+y["n"]
        else:
            def row(x):
                z=x["distances"][label]["new"]
                return z["hit"],z["n"]
        a=np.asarray([[row(v) for v in line] for line in data]).sum(1)
        cols=a[sample].sum(1)
        return cols[:,0]/cols[:,1]
    for method in ("S","A","raw_T"):
        if method=="raw_T":
            delta=fraction("P_T",True)-fraction(method,True)
            item=summary["action_delta"][method]
        else:
            delta=fraction("P")-fraction(method)
            item=summary["delta"][method]
        require(np.allclose(np.percentile(delta,[2.5,97.5]),[item["lo"],item["hi"]],
                            rtol=0,atol=1e-12),"boot")


def sweep(stage):
    seal=read(REPORT/f"{stage}-seal.json")
    counts=read(store()/f"{stage}-counts.json")
    summary=read(store()/f"{stage}-results.json")
    require(seal["code"]==pins(),"revision")
    total=Counter()
    for i in (DEV if stage=="dev" else TEST):
        item=seal["scenes"][str(i)]
        require(check_scene(i)==item["raw"],"raw")
        lab,n,center=by_frame(i)
        raw=load_scene(i)
        require(np.array_equal(center,raw.x[:,:n],equal_nan=True),"centers")
        quads=first_view(i,raw)
        ids,cars=np.nonzero(lab==-1)
        ref=partition(ids,cars,cars,np.ones(len(cars),bool))
        total["reference"]+=len(ref)
        for lens in views(i):
            pin=item["views"][lens]
            t,p,c=stream(raw,i,lens)
            _,marks=setup(raw,quads,i,lens)
            require(fingerprint(t,p,*marks.values())==pin["input"],"sensor")
            with np.load(file(i,lens),allow_pickle=False) as a:
                h,tr,y=a["h"],a["tr"],a["y"]
            require(fingerprint(h,tr,y)==pin["output"],"output")
            observed=counts[str(i)][lens]
            pack=join(center,t,p,c,tr,n,observed["scope"])
            for j,key in enumerate(MAPS):
                check_metric(h[j],pack,observed["distances"][key])
            check_actions(ref,lab,t,c,tr,y,observed["behavior"])
            total.update(dict(streams=1,geometry=len(MAPS),actions=len(MOTION)*len(READ),
                              points=len(t),windows=observed["scope"]["eligible"]))
        del center,quads,lab,raw
        gc.collect()
        print("audit",stage,i,"OK",flush=True)
    if stage=="test":
        check_boot(counts,summary)
    return dict(total)


if __name__=="__main__":
    sys.addaudithook(offline)
    out={"dev":sweep("dev"),"test":sweep("test"),"paired_intervals":3,
         "ordered_draws":729,"mismatches":0}
    write(store()/"audit.json",out)
    print(out)
