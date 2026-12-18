"""Only run after all image-only predictions and timings have been sealed."""
from batch_data import *
from batch_core import order
from tb_stats import quant_spec,quant,summary
from registry import get_refs
from geometry import polygon,blob,bb,overlaps,allowed,match,boxes_xyxy
from collections import defaultdict,Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def run():
    rows=inventory();s=select(rows);d=seal(rows);assert d==json.loads((STORE/'seal.json').read_bytes())
    refs=get_refs(rows);cnt={g:dict(frames=0,gt=0,**{k:Counter() for k in 'SQBA'},**{pair+x:0 for pair in ('QB','SA','SQ') for x in ('99','tot','gain','loss')}) for g in ('hom','mix')}
    times={g:{k:defaultdict(list) for k in 'SQBA'} for g in cnt}
    shapes={g:{k:Counter() for k in 'SQBA'} for g in cnt}
    unstable={g:Counter() for g in cnt};aud=0;missing=Counter();equal_geometry=Counter()
    def links(m,t):
        nonlocal aud
        f=match(m,t);m2=int(np.sum(maximum_bipartite_matching(csr_matrix(m>=t),perm_type='column')>=0)) if min(m.shape) else 0;assert len(f)==m2;aud+=1;return set(f.values())
    for i,(g,gg,ids) in enumerate(s):
        a=json.loads(packet(i).read_bytes())['arms'];tt=json.loads(timing(i).read_bytes());b=cnt[g]
        for k,v in a.items():
            baseline=[len(o['boxes']) for o in v];assert baseline==tt[0][k]['num']
            assert all(len(z['boxes'])==len(z['masks']) for z in v)
            for r,timeset in enumerate(tt):
                tm=timeset[k];unstable[g][k]+=int(tm['num']!=baseline)
                times[g][k]['ms'].append(tm['ms']);times[g][k]['MiB'].append(tm['peak_B']/(1024**2))
                shapes[g][k]['/'.join('x'.join(map(str,shape)) for shape in tm['shapes'])]+=1
                assert tm['peak_B']>=tm['start_B']>0 and tm['ms']>0
        for r,timeset in enumerate(tt):
            q=timeset['Q']['shapes'];bbatch=timeset['B']['shapes'][0]
            assert len(q)==3 and all(v[1:]==bbatch[1:] for v in q)
            eq=all(v[1:]==timeset['A']['shapes'][0][1:] for v in timeset['S']['shapes'])
            equal_geometry[g]+=int(eq)
        for pos,idx in enumerate(ids):
            row=rows[idx];rr=refs.get((row['source'],row['key']));pix=row['size'];shape=tuple(pix[::-1])
            # Output-agreement compares full images even if a reference is missing.
            bv={k:np.array(v[pos]['boxes'],float).reshape(-1,4) for k,v in a.items()}
            for pair in ('QB','SA','SQ'):
                u,v=pair;m=links(bb(bv[u],bv[v]),.99);b[pair+'99']+=len(m);b[pair+'tot']+=len(bv[u])+len(bv[v])
            if rr is None:missing[g]+=1;continue
            gt=boxes_xyxy(rr['items']);ok=np.where(allowed(gt,rr['zone'],False))[0];gt=gt[ok];masks=[polygon(rr['items'][j]['segmentation'],shape) for j in ok]
            b['frames']+=1;b['gt']+=len(gt);found={}
            for k,boxes in bv.items():
                take=np.where(allowed(boxes,rr['zone'],False))[0];mat=bb(boxes[take],gt)
                mp=[blob(a[k][pos]['masks'][j],shape) for j in take];m=links(overlaps(mp,masks),.75);found[k]=m
                b[k].update(dict(p=len(take),box=len(links(mat,.50)),mask=len(m)))
            for pair in ('QB','SA','SQ'):
                u,v=pair;b[pair+'gain']+=len(found[v]-found[u]);b[pair+'loss']+=len(found[u]-found[v])
    qu={}
    for g in times:
        qu[g]={}
        for k in times[g]:
            qu[g][k]={}
            for dim,val in times[g][k].items():
                assert len(val)==90
                for tag,p in [('p50',.5),('p95',.95)]:
                    spec=quant_spec(val,p);out=quant(spec);assert abs(out-float(np.percentile(val,100*p)))<.00001;qu[g][k][tag+dim]=spec
    data=dict(counts=cnt,timing=qu,geometry_SA_same=equal_geometry,shapes=shapes,count_delta_repeats=unstable,missing=missing,independent_matching=aud)
    put(OUT/'seal.json',canonical(dict(**d,engine=json.loads((STORE/'engine.json').read_bytes()))));put(OUT/'counts.json',canonical(data));r=summary(data);put(OUT/'summary.json',canonical(r));print(json.dumps(r),flush=True);print('META',equal_geometry,unstable,missing,aud,shapes)
if __name__=='__main__':run()

