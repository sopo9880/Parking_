"""After verifying sealed selections, join timing truth and supplementary moving witnesses."""
from fixture import *
from oracle import oracle
from itertools import combinations
def hist(a):
    k,n=np.unique(a,return_counts=True);return {str(int(x)):int(v) for x,v in zip(k,n)}
def score(stage):
    dig=read(OUT/f'{stage}-seal.json')['scenes'];rows=[]
    for sn in STAGES[stage]:
        x,fp=original(sn);views,bounds=geometry(x,sn)
        for regime in REGIMES:
            f,p,truth=network(sn,regime);a=np.load(private()/f'ct-{sn}-{regime}.npy',allow_pickle=False)
            assert h(a.tobytes())==dig[str(sn)][regime]
            # Independent exhaustive comparisons every 37th query including end.
            audit=0
            for j in sorted(set(range((sn%5),len(QS),37))|{0,len(QS)-1}):
                now=int(QS[j]);fr=[u for u in f if now-300<u[0]<=now];pr=[u for u in p if now-250<u[0]<=now]
                for k,m in enumerate(MODES):
                    assert tuple(a[j,k])==(oracle(fr,pr,now,m) or (-1,-1,-1)),(sn,regime,now,m);audit+=1
            g={}
            look=np.zeros(13000,int)
            for key,t in truth.items():look[key]=t
            real=look[a.clip(min=0)]
            for k,m in enumerate(MODES):
                good=a[:,k,0]!=-1;re=real[good,k,:]
                spans=np.ptp(re,axis=1)*10;ages=QS[good]-re.min(1)*10
                mismatch=spans>10;old=ages>80
                g[m]=dict(queries=len(QS),reports=int(good.sum()),false=int(mismatch.sum()),too_old=int(old.sum()),
                          future=int((QS[good]<re.max(1)*10).sum()),span_hist=hist(spans),age_hist=hist(ages),
                          before=int((good&(QS<4500)).sum()),after=int((good&(QS>=4500)).sum()))
            common=(a[:,0,0]!=-1)&(a[:,3,0]!=-1);qt=(QS[common]//10);dist=[[],[]]
            moving=np.linalg.norm(x[qt+2]-x[qt-2],axis=2)>=.8
            for i,j in combinations(range(3),2):
                vs=[]
                for k in (0,3):
                    ref=real[common,k];vs.append(np.linalg.norm(views[i,ref[:,i]]-views[j,ref[:,j]],axis=2))
                ok=moving&(x[qt,:,0]>=max(bounds[i][0],bounds[j][0]))&(x[qt,:,0]<=min(bounds[i][1],bounds[j][1]))&np.isfinite(vs[0])&np.isfinite(vs[1])
                for v,ds in zip(vs,dist):ds.extend(np.ceil(v[ok]*100).astype(int).tolist())
            rows.append(dict(scene=sn,regime=regime,methods=g,probes=len(p),frames=len(f),cache_fp=fp,oracle=audit,pair_hist={m:hist(ds) for m,ds in zip('RG',dist)}))
    dest=OUT/(stage+'-counts.json')
    if dest.exists():assert read(dest)==rows
    else:dump(dest,rows)
if __name__=='__main__':
    for st in sys.argv[1:]:score(st)
