"""Label-bearing, after CH01 + NR01 seals; archive fingerprints checked across public inventory."""
from context_io import *
from halo import seam
from registry import get_refs
from geometry import polygon,blob,bb,match,overlaps,boxes_xyxy,allowed
from fingerprints import add
from collections import defaultdict,Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def run():
    rows=inventory();cseal=seal(rows);assert cseal==json.loads((STORE/'seal.json').read_bytes())
    sys.path.insert(0,str(ROOT/'native_resolution'))
    from inputs import make_seal as nrseal
    nr=nrseal(rows);pub=json.loads((ROOT/'reports/native-resolution/seal.json').read_bytes());assert nr['predictions']==pub['predictions']
    refs=get_refs(rows);dig={'H':hashlib.sha256()};blocks=defaultdict(lambda:defaultdict(Counter));missing=Counter();clock=defaultdict(list);aud=0
    from pycocotools import mask as coco
    from data import canvas
    pairchecks=0;maxerr=0.
    for i,r in enumerate(rows):
        old=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());assert (old['pixel'],old['index'],old['part'])==(r['pixel'],i,0)
        add(dig,old['out'],bytes.fromhex(r['pixel']))
        if not keep(r):continue
        g=group(r);rr=refs.get((r['source'],r['key']));tt=json.loads(timing(i).read_bytes())
        for arm,v in tt.items():clock[g+'_'+arm].append(v)
        if rr is None:missing[g]+=1;continue
        a=json.loads(packet(i).read_bytes())['arms'];a['H']={k:old['out'][k]['H'] for k in ('boxes','masks')}
        if g in ('day','night'):a['N']=json.loads((NR/'out'/f'{i:04d}.json').read_bytes())['arms']['N']
        shape=tuple(r['size'][::-1]);w,h=r['size'];entries=rr['items'];tg=boxes_xyxy(entries);vk=np.where(allowed(tg,rr['zone'],False))[0];tg=tg[vk]
        truth=[polygon(entries[j]['segmentation'],shape) for j in vk];sm={j for j,v in enumerate(truth) if v.area<1024};ed={j for j,v in enumerate(tg) if seam(v,w,h)}
        b=blocks[g][str(rr['block'])];b.update(dict(frames=1,gt=len(tg),seam=len(ed),small=len(sm)))
        found={}
        for k,d in a.items():
            bx=np.array(d['boxes'],float).reshape(-1,4);ok=np.where(allowed(bx,rr['zone'],False))[0];bx=bx[ok];mp=[d['masks'][i2] for i2 in ok]
            pa=[blob(v,shape) for v in mp];boxmat=bb(bx,tg);mm=overlaps(pa,truth)
            targets=[]
            for mat,th in [(boxmat,.50),(mm,.75)]:
                links=match(mat,th);count=int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(mat>=th),perm_type='column')>=0)) if min(mat.shape) else 0
                assert len(links)==count==len(set(links.values()));targets.append(set(links.values()));aud+=1
            hit,msk=targets;found[k]=hit
            for z,n in [('p',len(bx)),('box',len(hit)),('ed',len(hit&ed)),('sm',len(hit&sm)),('mask',len(msk))]:b[k+z]+=n
            if k in 'WC' and len(pa) and len(tg):
                j=int(np.argmax([t.area for t in pa]));j2=int(np.argmax(mm[j]));j3=int(np.argmax(boxmat[j]))
                typ=coco.encode(np.asfortranarray(canvas(mp[j],shape)))
                gt=coco.merge(coco.frPyObjects(entries[vk[j2]]['segmentation'],h,w))
                xy=bx[j].copy();xy[2:]-=xy[:2]
                e=max(abs(float(coco.iou([typ],[gt],[0])[0,0])-mm[j,j2]),abs(float(coco.iou([xy.tolist()],[entries[vk[j3]]['bbox']],[0])[0,0])-boxmat[j,j3]))
                assert e<1e-9;maxerr=max(maxerr,float(e));pairchecks+=1
        b['edge_gain']+=len((found['W']-found['C'])&ed);b['edge_loss']+=len((found['C']-found['W'])&ed)
    assert dig['H'].hexdigest()==pub['archive']['H']
    out={g:[dict(bs[z]) for z in sorted(bs)] for g,bs in sorted(blocks.items())}
    times={}
    for cat,gs in {'NDIS':['day','night'],'CNR':[g for g in blocks if g.startswith('cam')],'UFPR05':['ufpr05']}.items():
        for k in 'WC':
            t=[v for g in gs for v in clock[g+'_'+k]]
            times[cat+k]=[len(t),round(float(np.median(t)),2),round(float(np.percentile(t,90)),2)]
    proof=dict(**cseal,prior_N=nr['predictions'],prior_H=dig['H'].hexdigest(),engine=json.loads((STORE/'engine.json').read_bytes()))
    data=dict(blocks=out,missing=missing,clock=times,cardinality=aud,independent_pairs_per_type=pairchecks,max_COCO_error=maxerr)
    put(OUT/'seal.json',canonical(proof));put(OUT/'counts.json',canonical(data))
    # Explicitly resolve only this study's summarizer: previous code is in sys.path.
    import importlib.util
    spec=importlib.util.spec_from_file_location('chsum',HERE/'stats_ch.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);result=m.summary(data)
    put(OUT/'summary.json',canonical(result));print(json.dumps(result),flush=True);print('timings',times,'audit',aud,pairchecks,maxerr,'missing',dict(missing))
if __name__=='__main__':run()

