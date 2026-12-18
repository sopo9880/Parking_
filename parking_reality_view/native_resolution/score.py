"""Score only after the private full prediction ledger has been sealed."""
from inputs import *
from core import seam,tiles
from registry import get_refs
from geometry import polygon,blob,allowed,bb,boxes_xyxy,match,overlaps
from corpus import add
from collections import defaultdict,Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def assign(a,t):
    m=match(a,t)
    n=int(np.sum(maximum_bipartite_matching(csr_matrix(a>=t),perm_type='column')>=0)) if min(a.shape) else 0
    assert len(m)==n and len(m)==len(set(m.values()))
    return set(m.values())
def run():
    rows=inventory();selection=dict(selected(rows));seal=make_seal(rows)
    assert seal==json.loads((STORE/'seal.json').read_bytes())
    blocks=defaultdict(lambda:defaultdict(Counter));missing=Counter();times=defaultdict(list)
    refs=get_refs(rows);hh={k:hashlib.sha256() for k in 'YH'};grids=0;auds=0
    for i,r in enumerate(rows):
        old=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());assert (old['index'],old['pixel'],old['part'])==(i,r['pixel'],0)
        add(hh,old['out'],bytes.fromhex(r['pixel']))
        if i not in selection:continue
        ag=json.loads(packet(i).read_bytes())['arms'];tt=json.loads(timing(i).read_bytes());g=group(r)
        for k in 'NL':times[g+'_'+k].append(tt[k])
        ref=refs.get((r['source'],r['key']))
        if ref is None:missing[g]+=1;continue
        w,h=r['size'];shape=(h,w);clears=[0,w//3,2*w//3,w];gh=[0,h//2,h]
        for ci,(core,crop) in enumerate(tiles(w,h)):
            j,z=divmod(ci,3);assert core==(clears[z],gh[j],clears[z+1],gh[j+1]);grids+=1
        b=blocks[g][str(ref['block'])];b['frames']+=1
        tbox=boxes_xyxy(ref['items']);valid=np.where(allowed(tbox,ref['zone'],False))[0];tbox=tbox[valid]
        target=[polygon(ref['items'][k]['segmentation'],shape) for k in valid];assert all(a.area for a in target)
        small={j for j,a in enumerate(target) if a.area<1024};edge={j for j,v in enumerate(tbox) if seam(v,w,h)}
        b.update(dict(gt=len(target),small=len(small),seam=len(edge)))
        for k in 'YH':
            ag[k]={z:old['out'][z][k] for z in ('boxes','masks')}
        found={}
        for k in 'YLNH':
            a=ag[k];x=np.array(a['boxes'],float).reshape(-1,4);idx=np.where(allowed(x,ref['zone'],False))[0]
            x=x[idx];m=[blob(a['masks'][j],shape) for j in idx]
            assert len(a['boxes'])==len(a['masks']) and all(0<=v[0]<=v[2]<=w and 0<=v[1]<=v[3]<=h for v in x)
            u=assign(bb(x,tbox),.50);v=assign(overlaps(m,target),.75);auds+=2;found[k]=u
            for flag,n in [('p',len(x)),('tp',len(u)),('sm',len(u&small)),('ed',len(u&edge)),('m75',len(v))]:b[k+flag]+=int(n)
        for a in 'LH':
            b['gain'+a]+=len((found['N']-found[a])&small);b['loss'+a]+=len((found[a]-found['N'])&small)
    expected=json.loads((ROOT/'reports/vehicle-masks/public-fingerprints.json').read_bytes())['methods']
    assert all(d.hexdigest()==expected[k] for k,d in hh.items())
    # No private paths, image IDs, instance coordinates, archive bytes or predictions leave the machine.
    out={g:[dict(v) for _,v in sorted(mm.items())] for g,mm in sorted(blocks.items())}
    clock={g:{'n':len(vals),'p50_ms':round(float(np.median(vals)),2),'p90_ms':round(float(np.percentile(vals,90)),2)} for g,vals in sorted(times.items())}
    for cat in ('NDIS','CNR'):
        for k in 'NL':
            arr=[v for g,vals in times.items() if g.endswith('_'+k) and ((g.startswith('cam'))==(cat=='CNR')) for v in vals]
            clock[cat+'_'+k]={'n':len(arr),'p50_ms':round(float(np.median(arr)),2),'p90_ms':round(float(np.percentile(arr,90)),2)}
    put(OUT/'counts.json',canonical(dict(blocks=out,missing=missing,matches_checked=auds,grid_checks=grids,clock=clock)))
    put(OUT/'seal.json',canonical(dict(**seal,archive={k:v.hexdigest() for k,v in hh.items()},engine=json.loads((STORE/'engine.json').read_bytes()))))
    from summarize import summary
    result=summary(json.loads((OUT/'counts.json').read_bytes()));put(OUT/'summary.json',canonical(result))
    print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':run()

