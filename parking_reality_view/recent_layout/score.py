from rlm_stats import calc
from refresh_maps import STORE,OUT,EV,path,seal,cohort,canonical,put,sha,data_for
from math_bay import matches,label,zone_mask
import json,numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def graph(a,b,r):
    ok=np.hypot(np.subtract.outer(a[:,0],b[:,0]),np.subtract.outer(a[:,1],b[:,1]))<=np.asarray(r)+1e-10
    return int((maximum_bipartite_matching(csr_matrix(ok),perm_type='column')>=0).sum()) if all(ok.shape) else 0
def main():
    lock=json.loads((STORE/'seal.json').read_bytes());assert lock['predictions']==seal();_,_,groups=cohort();dig={};d=dict(groups={},differences=0,cross_checks=0,gate_checks=0)
    for g,(a,b,late) in groups.items():
        z=json.loads(path(g).read_bytes());s=z['shape'];assert z['images']==[[r[0] for _,r in sec] for sec in (a,b,late)];m={k:np.asarray(v,float).reshape(-1,2) for k,v in z['maps'].items()};j1=graph(m['O'],m['R'],3.);j2=graph(m['L'],m['J'],3.)
        assert j1==z['comparison'][0][1] and j2==z['comparison'][1][1];p1=2*j1/(len(m['O'])+len(m['R']));p2=2*j2/(len(m['L'])+len(m['J']));gate='O' if p1>=.6 else ('R' if p2>=.65 else 'U');assert gate==z['choice'];d['gate_checks']+=1
        lab,dig[g]=data_for(g,[r for _,r in a+b+late],'spots')
        # Source annotations are inserted only in these separate diagnostic methods.
        def first(sec):
            key=next(r[2] for _,r in sec if r[2] in lab);return label(lab[key],s)[:,:2]
        m['AO']=first(a);m['AR']=first(b);m['U']=np.empty((0,2));methods=('O','R','G','GR','AO','AR')
        out={k:dict(tp=0,truth=0,pred=0,said=0,empty=0,occupied=0,phantom=0) for k in methods};num=0
        for (_,r),row in zip(late,z['late'],strict=True):
            assert row['pixel']==r[0]
            if r[2] not in lab:continue
            num+=1;sp=lab[r[2]];gt=label(sp,s)
            for k in methods:
                kk=(gate if k=='G' else ('R' if gate=='U' else gate) if k=='GR' else k);orig=m[kk];mask=zone_mask(orig,sp[0],s);pts=orig[mask]
                mm=matches(pts,gt);assert graph(pts,gt[:,:2],gt[:,2])==len(mm);d['cross_checks']+=1
                v=out[k];v['tp']+=len(mm);v['truth']+=len(gt);v['pred']+=len(pts)
                if kk in ('O','R'):
                    free=np.asarray(row['empty'][kk],bool)[mask];link={i:int(gt[j,3]) for i,j in mm};counts=[0,0,0]
                    for i in np.flatnonzero(free):counts[link.get(i,2)]+=1
                    alt=sum(bool(free[i]) and gt[j,3]==0 for i,j in mm);assert counts[0]==alt and sum(counts)==int(free.sum())
                    v['said']+=sum(counts);v['empty']+=counts[0];v['occupied']+=counts[1];v['phantom']+=counts[2]
        d['groups'][g]=dict(stages=[len(k) for k in (a,b,late)],days=[len({dt for dt,_ in k}) for k in (a,b,late)],labelled=num,choice=gate,similarity=[p1,p2],counts={k:len(m[k]) for k in ('O','R','AO','AR')},methods=out);print('scored',g,flush=True)
    put(OUT/'measurements.json',canonical(d));res=calc(d);put(OUT/'summary.json',canonical(res));put(OUT/'seal.json',canonical(dict(lock,archives=dig)));print(json.dumps(res),flush=True)
if __name__=='__main__':main()

