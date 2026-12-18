"""Independent annotation-side audit: freeze H assignments before testing new boxes."""
from zw_data import *
from wstats import summary
from witness import combine,overlap,boxes
from geometry import bb,match
from fingerprints import add
from registry import get_refs
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from collections import Counter
import numpy as np,math
def in_cells(b,shape,v):
    h,w=shape;xy=(b[:,:2]+b[:,2:])*.5
    sx=np.clip(np.floor(xy[:,0]*16/w).astype(int),0,15);sy=np.clip(np.floor(xy[:,1]*9/h).astype(int),0,8)
    return b[(xy[:,0]>=0)&(xy[:,0]<=w)&(xy[:,1]>=0)&(xy[:,1]<=h)&v[sy,sx]]
def maxcount(a,t=.5):
    return int(np.sum(maximum_bipartite_matching(csr_matrix(a>=t),perm_type='column')>=0)) if min(a.shape) else 0
def main():
    rows,br,gr=split();s=read(STORE/'seal.json');assert seal(gr)==s['predictions'] and s['code']=={q:sha((HERE/q).read_bytes()) for q in s['code']}
    # Validate the output populations used for original global H, not only per-row indices.
    dh={'H':hashlib.sha256()}
    for i,r in enumerate(rows):
        v=read(LAB/'public'/f'{i:04d}-0.json');assert v['pixel']==r['pixel'];add(dh,v['out'],bytes.fromhex(r['pixel']))
    old=read(ROOT/'reports/vehicle-masks/public-fingerprints.json')['methods']['H'];assert dh['H'].hexdigest()==old
    bseal=extra.seal(br);assert bseal==read(LAB/'bridge/bridge-lock.json')
    refs=get_refs(rows);d={};aud=Counter()
    for g in GROUPS:
        rs=gr[g];label=data_for(g,rs,'cars')[0] if g not in ('day','night') else {r[2]:(a['zone'],a['items']) for r in rs for a in [refs.get(('ndis',r[2]))] if a is not None}
        counts=Counter();methods={k:Counter() for k in 'HMRBLU'};ms=[]
        for j,r in enumerate(rs):
            counts['selected']+=1
            if r[2] not in label:counts['missing_label']+=1;continue
            pk=read(packet(g,j));sh=pk['shape'];zone,items=label[r[2]];v=valid(sh,zone)
            if not v.any():counts['no_cells']+=1;continue
            ms.append(pk['ms']);bs={k:boxes(a) for k,a in [('H',getH(r)),('R',pk['R']),('W',pk['W']),('truth',boxes_xyxy(items))]};grids={}
            for k,a in bs.items():
                b,xy=values(a,sh);assert np.array_equal(b,hist(xy,sh));grids[k]=b;bs[k]=in_cells(a,sh,v);assert len(bs[k])==b[v].sum();aud['histograms']+=1
            truth=bs['truth'];h=bs['H'];iou=bb(h,truth);hi=match(iou,.5);assert len(hi)==maxcount(iou)
            rem=truth[[k for k in range(len(truth)) if k not in set(hi.values())]]
            for k in ('W','R'):
                z=bb(bs[k],rem);assert np.allclose(z,overlap(bs[k],rem));cnt=len(match(z,.5));assert cnt==maxcount(z)
                counts[k+'_new']+=len(bs[k]);counts[k+'_tp']+=cnt
            aud['matchings']+=3
            est=combine(grids['H'],pk['M'],grids['W'],grids['R']);target=grids['truth'][v];empty=target==0
            counts.update(dict(frames=1,full_cells=len(target),empty=int(empty.sum()),truth=int(target.sum()),H=len(h),H_tp=len(hi)))
            assert np.all(est['L']<=est['B']+1e-12) and np.all(est['L']>=est['H']) and np.all(est['L']<=est['U']+1e-12)
            for k,b in est.items():
                y=b[v];e=y-target;metrics=dict(cell=float(np.abs(e).mean()),frame=abs(float(e.sum())),bias=float(e.sum()))
                if empty.any():metrics['empty']=float(y[empty].mean())
                diff=[float(a)-int(b) for a,b in zip(y,target,strict=True)]
                assert abs(math.fsum(map(abs,diff))/len(diff)-metrics['cell'])<1e-8 and abs(abs(math.fsum(diff))-metrics['frame'])<1e-8
                for n,vl in metrics.items():methods[k]['sum_'+n]+=vl;methods[k]['n_'+n]+=1
                aud['method_frames']+=1
        assert counts['selected']==counts['frames']+counts['missing_label']+counts['no_cells']
        d[g]=dict(counts=counts,m=methods,extra_zoom_median_ms=float(np.median(ms)))
    z={'cameras':d,'audit':aud};u=summary(z);put(OUT/'counts.json',canonical(z));put(OUT/'summary.json',canonical(u));put(OUT/'seal.json',canonical(dict(**s,old_H=old,bridge=bseal['rows'])))
    for g,m in u['groups'].items():print(g,{k:round(v['cell'],4) for k,v in m.items()},'frame',{k:round(v['frame'],2) for k,v in m.items()},'empty',{k:round(m[k]['empty'],4) for k in 'HL'},flush=True)
    print('CHECKS',u['criteria'],dict(aud),'BOXES',[(g,{k:v['counts'].get(k,0) for k in ('frames','truth','W_new','W_tp','R_new','R_tp')}) for g,v in d.items()],flush=True)
if __name__=='__main__':main()
