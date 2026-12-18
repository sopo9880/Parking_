"""Use public annotations only after experiments are frozen. Full-canvas equality vs lossless packets."""
from rb_data import *
from rb_stats import spec,q,summary
from registry import get_refs
from geometry import polygon,blob,bb,match,overlaps,allowed,boxes_xyxy
from data import canvas,unpack
from fingerprints import add
from collections import defaultdict,Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def run():
    rows=inventory();seal1=seal(rows);assert seal1==json.loads((STORE/'seal.json').read_bytes())
    ids=set(selected(rows));refs=get_refs(rows);dh={'Y':hashlib.sha256()};aud=0;checked_masks=0;co=0;worst=0.;missing=Counter()
    def new():return dict(frames=0,raw=0,gt=0,past_equal=0,past_compared=0,past_box_eq=0,past_mask_eq=0,**{k:Counter(p=0,tp=0,bytes=0,empty=0,diff_masks=0,diff_pixels=0,encoded_bytes=0) for k in 'FRG'})
    cnt={k:new() for k in ('CNR','day','night','NDIS','UFPR05')};times={g:{k:defaultdict(list) for k in 'FRG'} for g in cnt}
    from pycocotools import mask as coco
    for i,r in enumerate(rows):
        old=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());assert old['pixel']==r['pixel'] and old['index']==i
        add(dh,old['out'],bytes.fromhex(r['pixel']))
        if i not in ids:continue
        pk=json.loads(packet(i).read_bytes());tt=json.loads(tim(i).read_bytes());bxs=pk['boxes'];arms=pk['arms'];shape=tuple(r['size'][::-1]);sel=[j for j,v in enumerate(arms['F']) if v[2]]
        past=old['out'];bb0=[bxs[j] for j in sel];mm0=[arms['F'][j] for j in sel];oldmatch=bb0==past['boxes']['Y'] and mm0==past['masks']['Y']
        g='CNR' if r['source']=='cnr' else 'UFPR05' if r['source']=='pk_camera' else group(r);gps=[g,'NDIS'] if g in ('day','night') else [g]
        for gg in gps:
            c=cnt[gg];c['frames']+=1;c['raw']+=len(bxs);c['past_equal']+=int(oldmatch);c['past_compared']+=1
            c['past_box_eq']+=int(bb0==past['boxes']['Y']);c['past_mask_eq']+=int(mm0==past['masks']['Y'])
        for k in 'FRG':
            v=arms[k];diff=px=0
            for a,b in zip(arms['F'],v,strict=True):
                if a!=b:
                    n=int(np.count_nonzero(canvas(a,shape)!=canvas(b,shape)));diff+=int(n>0);px+=n
            if k in 'RG':checked_masks+=len(v)
            nbytes=tt[0][k]['bytes'];assert all(z[k]['bytes']==nbytes for z in tt)
            if k=='F':assert nbytes==len(v)*int(np.prod(shape))
            assert nbytes<=tt[0]['F']['bytes']
            ncompact=sum(len(z[4]) for z in v)
            for gg in gps:
                c=cnt[gg][k];c.update(dict(bytes=nbytes,diff_masks=diff,diff_pixels=px,empty=sum(not z[2] for z in v),encoded_bytes=ncompact))
                tm=times[gg][k]
                for e in tt:
                    e=e[k];tm['ms'].append(e['ms']);tm['extraMiB'].append(e['extra']/2**20);tm['peakMiB'].append(e['peak']/2**20)
        rr=refs.get((r['source'],r['key']))
        if rr is None:missing[g]+=1;continue
        gt=boxes_xyxy(rr['items']);take=np.where(allowed(gt,rr['zone'],False))[0];gt=gt[take];truth=[polygon(rr['items'][j]['segmentation'],shape) for j in take]
        for gg in gps:cnt[gg]['gt']+=len(gt)
        for k in 'FRG':
            v=arms[k];valid=[j for j,pa in enumerate(v) if pa[2]];boxes=np.array([bxs[j] for j in valid]).reshape(-1,4);use=[valid[j] for j in np.where(allowed(boxes,rr['zone'],False))[0]]
            mp=[blob(v[j],shape) for j in use];mat=overlaps(mp,truth);lk=match(mat,.75);other=int(np.sum(maximum_bipartite_matching(csr_matrix(mat>=.75),perm_type='column')>=0)) if min(mat.shape) else 0
            assert len(lk)==other;aud+=1
            if k=='G' and mp and truth:
                j=int(np.argmax([a.area for a in mp]));j2=int(np.argmax(mat[j]));a=coco.encode(np.asfortranarray(canvas(v[use[j]],shape)))
                b=coco.merge(coco.frPyObjects(rr['items'][take[j2]]['segmentation'],*shape));e=abs(float(coco.iou([a],[b],[0])[0,0])-mat[j,j2]);assert e<1e-9;co+=1;worst=max(worst,e)
            for gg in gps:cnt[gg][k].update(dict(p=len(mp),tp=len(lk)))
    ref=json.loads((ROOT/'reports/vehicle-masks/public-fingerprints.json').read_bytes())['methods']['Y'];assert dh['Y'].hexdigest()==ref
    qq={}
    for g,mt in times.items():
        qq[g]={}
        for k,m in mt.items():
            qq[g][k]={}
            for dim,arr in m.items():
                for name,p in [('p50',.5),('p95',.95)]:
                    s=spec(arr,p);assert abs(q(s)-np.percentile(arr,p*100))<1e-5;qq[g][k][name+dim]=s
    proof=dict(**seal1,previous_Y=ref,engine=json.loads((STORE/'env.json').read_bytes()))
    result=dict(counts=cnt,times=qq,missing=missing,checked_mask_pairs=checked_masks,cardinality=aud,COCO=co,max_error=worst)
    put(OUT/'seal.json',canonical(proof));put(OUT/'counts.json',canonical(result));r=summary(result);put(OUT/'summary.json',canonical(r))
    print(json.dumps(r),flush=True);print('audit',checked_masks,aud,co,worst,dict(missing),flush=True)
if __name__=='__main__':run()

