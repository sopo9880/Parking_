"""Evaluation only. Decompose the observed box bias with the same visible vehicles."""
from collections import Counter,defaultdict
import numpy as np
from make_views import static,DLP,REFERENCE,load
from storage import ROOT,code,sha,read,save
from layout import PAIRS,project,match
from optics import observe,projection,image,corners,SIZE
from measure import seal,percentiles
from fit_only import BLIND


def coordinates(body,p):
    idx,feet,visible,bottom=observe(p,body)
    xyz=corners(body[idx])
    pixels,depth=image(p,xyz)
    xy0=pixels.min(1)
    xy1=pixels.max(1)
    clipped=((xy0<0)|(xy1>SIZE)).any(1)
    lo=np.clip(xy0,0,SIZE)
    hi=np.clip(xy1,0,SIZE)
    d=image(p,xyz.mean(1))[1]
    ov=np.prod(np.maximum(0,np.minimum(hi[:,None],hi[None,:])-np.maximum(lo[:,None],lo[None,:])),axis=-1)
    behind=((ov>0)&(d[:,None]>d[None,:])).any(1)
    height=corners(body[:1])[0,:,2].max()*.5
    points=image(p,xyz.mean(1))[0]
    tags={'floor_ref':(feet,0.),'body_mid_ref':(points,height),
          'box_mid_floor':((lo+hi)*.5,0.),'box_mid_midplane':((lo+hi)*.5,height),
          'box_bottom':(bottom,0.)}
    tables={}
    for k,(coords,z) in tags.items():
        m=p[:,[0,1,3]].copy()
        m[:,2]+=p[:,2]*z
        tables[k]=(coords[visible].round(5),m)
    return idx[visible],tables,clipped[visible],behind[visible]


def evaluate():
    seal()
    xs=load(BLIND)
    ys=load(REFERENCE)
    source=read(ROOT/'source.json')
    assert sha(ROOT/'source.json')==read(ROOT/'views.json')['catalog_sha256']
    assert all(sha(DLP/r['file'])==r['sha256'] for r in source['files'] if 'obstacles' in r['file'])
    terms=defaultdict(Counter)
    errs=defaultdict(list)
    transfer=defaultdict(list)
    for key,rec in ys.items():
        if rec['dynamic'] or rec['mode']!='bottom':
            continue
        scene=rec['clip']
        body=np.array([z[1] for z in static(scene) if min(z[1][3:])>0 and np.isfinite(z[1]).all()])
        views=[coordinates(body,projection(scene,i)) for i in range(3)]
        for i,(idx,table,clipped,occ) in enumerate(views):
            order=[idx.tolist().index(n) for n in rec['frames'][0]['ids'][i]]
            assert len(idx)==len(order) and np.allclose(table['box_bottom'][0][order],np.asarray(xs[key][0][i]).reshape(-1,2))
            for k,(coords,h) in table.items():
                err=np.linalg.norm(project(np.linalg.inv(h),coords)-body[idx,:2],axis=1)
                for name,mask in [('all',np.ones(len(idx),bool)),('clipped',clipped),('uncut',~clipped),
                             ('uncut_without_nearer_rect',~clipped&~occ)]:
                    errs[k,name].extend(err[mask])
        for i,j in PAIRS:
            a,x,ca,oa=views[i]
            b,y,cb,ob=views[j]
            common,u,v=np.intersect1d(a,b,assume_unique=True,return_indices=True)
            for k in x:
                left,l=x[k]
                right,r=y[k]
                h=r@np.linalg.inv(l)
                accepted=match(h,left,right)
                correct=set(int(a[t]) for t,w in accepted if a[t]==b[w])
                distance=np.maximum(np.linalg.norm(project(h,left[u])-right[v],axis=1),
                          np.linalg.norm(project(np.linalg.inv(h),right[v])-left[u],axis=1))
                cut=ca[u]|cb[v]
                for name,subset in [('all',np.ones(len(u),bool)),('clipped',cut),('uncut',~cut),
                          ('uncut_without_nearer_rect',~cut&~oa[u]&~ob[v])]:
                    z=terms[k,name]
                    z['possible']+=int(subset.sum())
                    z['recovered']+=len(correct.intersection(common[subset]))
                    transfer[k,name].extend(distance[subset])
                    if name=='all':
                        z['wrong']+=len(accepted)-len(correct)
    out=defaultdict(dict)
    for (k,group),counts in terms.items():
        out[k][group]=dict(counts=counts,virtual_error_m=percentiles(errs[k,group]),
                         worst_direction_px=percentiles(transfer[k,group]))
    for k,s in out.items():
        assert s['all']['counts']['possible']==s['clipped']['counts']['possible']+s['uncut']['counts']['possible']
        print(k,s['all']['counts'],s['uncut_without_nearer_rect']['counts'],
              s['all']['virtual_error_m']['p50'],s['uncut_without_nearer_rect']['virtual_error_m']['p50'])
    z=read(ROOT/'diagnosis.json')['condition']
    for k,ref in (('box_bottom','bottom'),('floor_ref','visible_center')):
        t=out[k]['all']['counts']
        source=z[ref]['totals']
        assert t['possible']==source['shared'] and t['recovered']==source['pass_known_transform']
        assert t['wrong']==source['different_known_transform']
    save(ROOT/'offsets.json',dict(values=out,source=sha(REFERENCE),evaluation_only=True,program=code('offsets.py')))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    evaluate()
