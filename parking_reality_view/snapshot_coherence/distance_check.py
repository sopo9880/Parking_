"""Second reduction: start from captured observation arrays; no scoring imports."""
from collections import Counter
from data import *
def check(stage):
    doc=read(OUT/f'{stage}-counts.json')['rows']; index={(z['scene'],z['regime']):z for z in doc}
    seen=0;pairs=0
    for sn in STAGES[stage]:
        x,fp=original(sn);vs,boxes=geometry(x,sn)
        for regime in REGIMES:
            row=index[sn,regime]; a=np.load(private()/f'sc-{sn}-{regime}.npy')
            assert row['source_cache_sha256']==fp
            _,truth=traffic(sn,regime)
            lookup=np.zeros(13000,int)
            for k,t in truth.items():lookup[k]=t
            b=lookup[a[:,:,:,1].clip(min=0)]
            qt=np.arange(10,N)
            ok=(a[:,1,0,0]!=-1)&(a[:,3,0,0]!=-1)
            qt=qt[ok];b=b[ok];hists=[Counter(),Counter()]
            for p,q in ((0,1),(0,2),(1,2)):
                c=x[qt];dx,dy=np.moveaxis(x[qt+2]-x[qt-2],2,0)
                moving=(dx*dx+dy*dy)>=.64
                shared=moving&(c[:,:,0]>=max(boxes[p][0],boxes[q][0]))&(c[:,:,0]<=min(boxes[p][1],boxes[q][1]))
                # Sort pairs of bin values jointly; preserve the paired denominator.
                measures=[]
                for mode in (1,3):
                    v=vs[p,b[:,mode,p]]-vs[q,b[:,mode,q]]
                    measures.append(np.hypot(v[:,:,0],v[:,:,1])*100)
                good=shared&np.isfinite(measures[0])&np.isfinite(measures[1])
                for i,ls in enumerate(measures):
                    bins=np.bincount(np.ceil(ls[good]).astype(int))
                    hists[i].update({str(j):int(n) for j,n in enumerate(bins) if n})
            for m,count in zip('NB',hists):assert dict(count)==row['matched'][m],(sn,regime,m)
            seen+=1;pairs+=sum(hists[0].values())
    result=dict(scene_regimes=seen,matched_observation_pairs=pairs,histogram_mismatches=0)
    p=OUT/(stage+'-distance-check.json')
    if p.exists():assert read(p)==result
    else:dump(p,result)
    print(stage,result)
if __name__=='__main__':
    for s in sys.argv[1:]:check(s)
