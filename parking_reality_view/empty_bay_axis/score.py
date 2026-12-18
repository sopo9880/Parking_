from eba_io import *
from eba_stats import calc
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import math
def blank():return dict(raw=0,reported=0,phantom=0,occupied=0,round=0,wrong_angle=0,ok=0,possible=0)
def main():
 st=load(STORE/'seal.json');assert st['predictions']==seal();_,mp=lookup();d=dict(sites={},angle_checks=0,matching_checks=0)
 for g in EV:
    z=load(path(g));p=np.array(z['p'],float).reshape(-1,2);fs=z['field'];rs=[mp[v['pixel']] for v in z['late']];labs,h=data_for(g,rs,'spots');m={k:blank() for k in 'DNHTQ'};n=0
    for r,t in zip(rs,z['late'],strict=True):
        k=r[2]
        if k not in labs:continue
        a=labs[k];sh=z['sh'];gt=label(a,sh);aux=[]
        for v in a[1]:
            q=label((a[0],[v]),sh)
            if len(q):aux.append((q[0],*polygon(v['segmentation'][0])[:2]))
        assert len(aux)==len(gt) and all(np.allclose(qq,gg) for (qq,ax,an),gg in zip(aux,gt))
        possible=sum(v[0][3]==0 and v[2]>=.2 for v in aux);n+=1
        j=np.flatnonzero(zone_mask(p,a[0],sh));ix=set(map(int,j));q=p[j];pairs=matches(q,gt);A=np.linalg.norm(q[:,None]-gt[None,:,:2],axis=2)<=gt[None,:,2]+1e-10;match={int(j[i]):k for i,k in pairs};assert len(set(match.values()))==len(pairs)==sum(maximum_bipartite_matching(csr_matrix(A),perm_type='column')>=0);d['matching_checks']+=1
        for method,sel in t['options'].items():
            v=m[method];v['possible']+=int(possible);v['raw']+=len(sel);direction=method if method in 'DN' else 'H'
            for i in sel:
                if i not in ix:continue
                v['reported']+=1
                if i not in match:key='phantom'
                else:
                    row,ax,an=aux[match[i]]
                    if row[3]!=0:key='occupied'
                    elif an<.2:key='round'
                    else:
                        u=fs[i][direction];err=float(angle(u,ax));dt=math.atan2(u[1],u[0])-math.atan2(ax[1],ax[0]);assert abs(err-abs(math.degrees((dt+math.pi)%(2*math.pi)-math.pi))/2)<2e-5
                        key='ok' if err<=15+1e-9 else 'wrong_angle';d['angle_checks']+=1
                v[key]+=1
    d['sites'][g]=dict(images=n,n_sites=len(p),witness_dates=z['training_dates'],vehicle_observations=z['n'],methods=m);print(g,n,m['T'],flush=True)
 out=calc(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(out));put(OUT/'method-seal.json',canonical(dict(code=st['code'])));print(out,flush=True)
if __name__=='__main__':main()
