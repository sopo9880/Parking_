"""Matched fixed-threshold metrics. Does not open any images, labels or prediction files."""
from collections import Counter
from itertools import product, permutations
import numpy as np


def ratio(a,b):
    return float(a/b) if b else None


def counts(x,y):
    """A row is one instant, columns are cameras. Changes never cross a slice boundary."""
    x,y = np.asarray(x,dtype=int), np.asarray(y,dtype=int)
    assert x.shape == y.shape and x.ndim==2 and x.size>0
    e=x-y
    s=e.sum(1)
    a=np.abs(e)
    dx,dy=np.diff(x,axis=0),np.diff(y,axis=0)
    return dict(n=x.size, times=len(x), ae=int(a.sum()), mae=float(a.mean()),
                rmse=float(np.sqrt(np.mean(e*e))), maximum=int(a.max()),
                zero_predictions=int((x==0).sum()), exact=int((a==0).sum()),
                over=int((e>0).sum()), under=int((e<0).sum()), signed=int(e.sum()),
                joint=int((a.sum(1)==0).sum()), sum_exact=int((s==0).sum()),
                sum_only=int(((s==0)&(a.sum(1)>0)).sum()), sum_mae=float(np.abs(s).mean()),
                changes=int((dy!=0).sum()), stable=int((dy==0).sum()),
                change_hit=int(((dy!=0)&(dx==dy)).sum()),
                direction_hit=int(((dy!=0)&(dx*dy>0)).sum()),
                stable_wrong=int(((dy==0)&(dx!=0)).sum()),
                rise_hit=int(((dy>0)&(dx==dy)).sum()), rises=int((dy>0).sum()),
                fall_hit=int(((dy<0)&(dx==dy)).sum()), falls=int((dy<0).sum()))


def site(x,y,names):
    result={k:counts(x[sl],y[sl]) for k,sl in
            [('all',slice(None)),('first30',slice(30)),('rest94',slice(30,None))]}
    result['camera']={k:counts(x[:,j:j+1],y[:,j:j+1]) for j,k in enumerate(names)}
    return result


def paired(a,b,y):
    e=np.abs(b-y)-np.abs(a-y)
    assert a.shape==b.shape==y.shape
    return dict(n=a.size,lower_error=int((e<0).sum()),higher_error=int((e>0).sum()),
                tied=int((e==0).sum()),changed=int((a!=b).sum()),
                gains=int(-np.minimum(e,0).sum()),losses=int(np.maximum(e,0).sum()),
                effect=int(e.sum()),added=int(np.maximum(b-a,0).sum()),
                removed=int(np.maximum(a-b,0).sum()))


def cube(data,y,names):
    """Every edge changes only one factor. Six path orderings, equally weighted."""
    axes=('input','model','head')
    choices=('PR','SB','EN')
    def at(t):
        return data[''.join(choices[i][k] for i,k in enumerate(t))]
    edges={a:{} for a in axes}
    effects={a:[] for a in axes}
    for i,a in enumerate(axes):
        for t in product((0,1),repeat=3):
            if t[i]:
                continue
            u=list(t)
            u[i]=1
            left,right=at(t),at(u)
            src=''.join(choices[j][k] for j,k in enumerate(t))
            edges[a][src]=dict(all=paired(left,right,y),camera={
                name:paired(left[:,j],right[:,j],y[:,j]) for j,name in enumerate(names)})
    def value(t):
        return int(np.abs(at(t)-y).sum())
    paths={}
    for order in permutations(range(3)):
        t=[0,0,0]
        path=[value(t)]
        for i in order:
            t[i]=1
            path.append(value(t))
            effects[axes[i]].append(path[-1]-path[-2])
        paths['/'.join(axes[i] for i in order)]=path
    average={a:sum(s)/6 for a,s in effects.items()}
    assert np.isclose(sum(average.values()),value([1]*3)-value([0]*3))
    return dict(edges=edges,permutation_ae=paths,mean_contribution_ae=average,
                mean_contribution_mae={k:v/y.size for k,v in average.items()})


def timing(ms):
    x=np.asarray(ms,dtype=float)
    assert x.ndim==1 and len(x)>0 and np.all(np.isfinite(x)) and x.min()>=0
    return dict(n=len(x),mean=float(x.mean()),p50=float(np.median(x)),
                p95=float(np.quantile(x,.95)),p99=float(np.quantile(x,.99)),
                max=float(x.max()),above500ms=int((x>500).sum()))


def add_photo(acc,p,g,box,mask,small,near,match):
    acc.update(images=1,pred=p,truth=g,ae=abs(p-g),se=(p-g)**2,exact=int(p==g),
               above=int(p>g),below=int(p<g),empty_gt=int(g==0))
    ids={}
    for prefix,matrix in [('box',box),('mask',mask)]:
        if matrix is None:
            continue
        for pct in (50,75):
            key=prefix+str(pct)
            m=match(matrix,pct/100)
            q=set(m.values())
            acc[key]+=len(q)
            acc[key+'_joint']+=int(p==g==len(q))
            acc[key+'_nonempty_joint']+=int(p==g==len(q)>0)
            ids[key]=q
    if mask is not None:
        seen=ids['mask75']
        acc.update(small=len(small),small_hit=len(seen & small),adjacent=len(near),
                   adjacent_hit=sum(i in seen and j in seen for i,j in near))
    return ids


def public_score(acc):
    n,p,g=acc['images'],acc['pred'],acc['truth']
    res=dict(acc,mae=acc['ae']/n,rmse=(acc['se']/n)**.5)
    for k in ['box50','box75','mask50','mask75']:
        if k not in acc:
            continue
        t=acc[k]
        res[k+'_f1']=ratio(2*t,p+g)
        res[k+'_fp']=p-t
        res[k+'_fn']=g-t
        res[k+'_precision']=ratio(t,p)
        res[k+'_recall']=ratio(t,g)
    if 'small' in acc:
        res['small_rate']=ratio(acc['small_hit'],acc['small'])
        res['adjacent_rate']=ratio(acc['adjacent_hit'],acc['adjacent'])
    return res


def gates(site_results,points,public,speed,exact_prior):
    tests={'IEO01_panel_replay':bool(exact_prior)}
    for source in ('P','R'):
        a,b=(site_results[source+s] for s in ('SE','SN'))
        m,n=a['all'],b['all']
        tests.update({source+'_'+k:bool(v) for k,v in {
            'reduce10':10*n['ae']<=9*m['ae'],
            'joint':n['joint']>=m['joint'],
            'changes':n['change_hit']>=m['change_hit'],
            'stable':n['stable_wrong']<=m['stable_wrong'],
            'panel_margin':all(b['camera'][cam]['mae']<=aa['mae']+.1+1e-12
                               for cam,aa in a['camera'].items()),
            'compute':speed[source]['SN']['bundle_ms']['p95']<=500}.items()})
    tests['points']=points['SN']['near20']>=points['SE']['near20']
    for dataset,d in public.items():
        a,b=d['SE'],d['SN']
        f='box50_f1' if dataset=='epfl' else 'mask75_f1'
        tests[dataset+'_'+f]=b[f]+.01+1e-12>=a[f]
        tests[dataset+'_joint']=b['box50_joint']>=a['box50_joint']
    a,b=(site_results[k]['all'] for k in ('prior_D','RSN'))
    d_tests={'ae':b['ae']<=a['ae'],'change_hit':b['change_hit']>=a['change_hit'],
             'stable_wrong':b['stable_wrong']<=a['stable_wrong'],
             'near20':points['SN']['near20']>=points['prior_D']['near20']}
    return dict(primary=tests,vs_D=d_tests,primary_pass=all(tests.values()),
                eligible_before_audit=all(tests.values()) and all(d_tests.values()))
