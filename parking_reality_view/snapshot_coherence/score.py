"""Unblind event truth and DLP coordinates only after checking the prediction digest."""
from data import *
from audit import verify
from itertools import combinations
def hist(x):
    k,c=np.unique(x,return_counts=True);return {str(int(a)):int(b) for a,b in zip(k,c)}
def calculate(sn,regime,a,x,views,bounds):
    arr=[]
    _,tr=traffic(sn,regime);query=np.arange(10,N)
    stats={}
    for j,m in enumerate("ANEB"):
        valid=a[:,j,0,0]>=0
        real=np.asarray([[tr[int(k)] if k!=-1 else 0 for k in row] for row in a[:,j,:,1]])
        arr.append(real)
        span=np.ptp(real[valid],axis=1);age=query[valid]-real[valid].min(1)
        stats[m]=dict(queries=len(query),reports=int(valid.sum()),actual_skew=hist(span),actual_age=hist(age),
                      hidden_skew=int(((span>1)&(np.ptp(a[valid,j,:,0],axis=1)<=1)).sum()))
    valid=(a[:,1,0,0]>=0)&(a[:,3,0,0]>=0)
    q=query[valid];n=arr[1][valid];b=arr[3][valid]
    motion=np.linalg.norm(x[q+2]-x[q-2],axis=2)>=.8
    distances=[[],[]]
    for c,v in combinations(range(3),2):
        overlap=motion&(x[q,:,0]>=max(bounds[c][0],bounds[v][0]))&(x[q,:,0]<=min(bounds[c][1],bounds[v][1]))
        dn=np.linalg.norm(views[c,n[:,c]]-views[v,n[:,v]],axis=2)
        db=np.linalg.norm(views[c,b[:,c]]-views[v,b[:,v]],axis=2)
        ok=overlap&np.isfinite(dn)&np.isfinite(db)
        for z,values in enumerate((dn,db)):distances[z].extend(np.ceil(values[ok]*100).astype(int).tolist())
    return dict(methods=stats,matched={m:hist(v) for m,v in zip("NB",distances)})
def run(stage):
    seal=read(OUT/f'{stage}-seal.json');rows=[];total=0
    for sn in STAGES[stage]:
        x,fp=original(sn);v,bb=geometry(x,sn)
        for r in REGIMES:
            a=np.load(private()/f'sc-{sn}-{r}.npy',allow_pickle=False)
            assert h(a.tobytes())==seal['scenes'][str(sn)][r]
            total+=verify(sn,r,a)
            rows.append(dict(scene=sn,regime=r,source_cache_sha256=fp,**calculate(sn,r,a,x,v,bb)))
    report={'decisions_rechecked':total,'rows':rows}
    p=OUT/f'{stage}-counts.json'
    if p.exists():assert read(p)==report
    else:dump(p,report)
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)
