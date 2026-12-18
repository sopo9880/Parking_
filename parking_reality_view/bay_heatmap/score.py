"""Open heldout labels only after sealed predictions; alternative sparse max matching rechecks cardinality."""
from predict import STORE,OUT,EV,chosen,hdr,seal,data_for,canonical,put,sha
from math_bay import label,matches,zone_mask
from result import summ
import numpy as np,json
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def main():
    lock=json.loads((STORE/'seal.json').read_bytes());assert lock['prediction']==seal()
    fit=json.loads((STORE/'fit.json').read_bytes());assert sha((STORE/'fit.json').read_bytes())==lock['fit']
    _,_,gs=chosen();res=dict(groups={},selection=fit['choice'],train_images={k:v[0] for k,v in fit['train'].items()},assign_checks=0,observed_checks=0);archives={}
    for g in EV:
        rs=gs[g];z=json.loads(hdr(g).read_bytes());assert z['images']==[r[0] for r in rs]
        labs,archives[g]=data_for(g,rs,'spots');keys=[r[2] for r in rs if r[2] in labs];assert keys
        shape=z['shape'];region=labs[keys[0]][0];truth=label(labs[keys[0]],shape)
        assert len(truth)>0 and len({tuple(np.round(x[:2],4)) for x in truth})==len(truth)
        # Same physical reference center in each labelled selected view; moving or missing geometry is not counted.
        obs=[{(round(a[0],4),round(a[1],4)):int(a[3]) for a in label(labs[v],shape)} for v in keys]
        never=set();stable=0
        for i,t in enumerate(truth):
            key=tuple(np.round(t[:2],4));v=[row.get(key) for row in obs]
            if all(i is not None for i in v):
                stable+=1
                if all(i==0 for i in v):never.add(i)
        zz=dict(labelled_frames=len(keys),selected=len(rs),reference=len(truth),stable=stable,never=len(never),methods={})
        for k,b in z['out'].items():
            allp=np.asarray(b,float).reshape(-1,2);pp=allp[zone_mask(allp,region,shape)]
            mm=matches(pp,truth)
            # Independent threshold implementation; rectangular graph padded by no artificial candidate.
            radius_sq=(truth[:,2]+1e-10)**2
            matrix=((np.add.outer(pp[:,0],-truth[:,0])**2+np.add.outer(pp[:,1],-truth[:,1])**2)<=radius_sq[None])
            count=int((maximum_bipartite_matching(csr_matrix(matrix),perm_type='column')>=0).sum()) if len(pp) else 0
            assert count==len(mm) and len({a for a,b in mm})==len({b for a,b in mm})==len(mm)
            for i,j in mm:assert matrix[i,j]
            n=sum(j in never for i,j in mm)
            assert n==len({j for _,j in mm}.intersection(never))
            zz['methods'][k]=dict(tp=len(mm),truth=len(truth),pred=len(pp),outside=len(allp)-len(pp),never_tp=n,never=len(never))
            res['assign_checks']+=1;res['observed_checks']+=len(mm)
        res['groups'][g]=zz;print(g,zz,flush=True)
    put(OUT/'measurements.json',canonical(res));put(OUT/'seal.json',canonical(dict(lock,heldout_annotation=archives)))
    summary=summ(res);put(OUT/'summary.json',canonical(summary));print('SUMMARY',summary,flush=True)
if __name__=='__main__':main()

