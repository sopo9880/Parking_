"""Unweighted integer pooling; block sensitivity in the standard library."""
import itertools, math
from settings import SCENES, VIEWS, KINDS, METHODS, AM, PM, TEST


def pool(cases):
    def sums(seq):
        return {k:sum(x[k] for x in seq) for k in seq[0]}
    scope=sums([r['scope'] for r in cases])
    m={}
    for key in METHODS:
        s=sums([r['methods'][key] for r in cases])
        n=s['pred']
        h=s['hit']
        g=scope['missing']
        both=n+g
        s.update(precision=h/n if n else None,recall=h/g if g else None,
                 f1=2*h/both if both else None,strict_f1=2*s['strict']/both if both else None,
                 lane_fraction=s['lane']/n if n else None,whole_f1=2*s['whole']/(scope['input']+n+scope['cells']))
        m[key]=s
    return dict(scope=scope,methods=m,both=sums([r['both'] for r in cases]),
                direct_f1=2*scope['direct']/(scope['input']+scope['cells']))


def percentile(v,q):
    a=sorted(v)
    k=q*(len(a)-1)
    lo=math.floor(k)
    hi=math.ceil(k)
    return a[lo]+(k-lo)*(a[hi]-a[lo])


def study(data,stage,kind,ids,views):
    return pool([data[str(i)][j][kind] for i in ids for j in views])


def paired(blocks,method='F'):
    def diff(ids):
        def f1(m):
            num=den=0
            for i in ids:
                cell=blocks[i]
                num+=2*cell['methods'][m]['hit']
                den+=cell['scope']['missing']+cell['methods'][m]['pred']
            return num/den
        return f1('R')-f1(method)
    vals=[diff(t) for t in itertools.product(range(3),range(3),range(3),range(3,6),range(3,6),range(3,6))]
    leave=[diff([j for j in range(6) if j!=i]) for i in range(6)]
    return dict(delta=diff(range(6)),interval=[percentile(vals,q) for q in (.025,.975)],
                leave=leave,draws=len(vals))


def results(data,stage):
    ids=SCENES[stage]
    views=VIEWS[stage]
    pooled={k:study(data,stage,k,ids,views) for k in KINDS}
    result=dict(pooled=pooled)
    if stage=='dev':
        return result
    byview={k:{j:study(data,stage,k,ids,j) for j in views} for k in ('base','bias')}
    compare={}
    for k in byview:
        blocks=[study(data,stage,k,TEST[i:i+3],views) for i in range(0,18,3)]
        compare[k]={m:paired(blocks,m) for m in ('F','M','F265','F285')}
    b=pooled['base']['methods']
    s=pooled['bias']['methods']
    main=compare['bias']['F']
    checks=dict(precision=(b['R']['precision'] or 0)>=.85,
                recall=b['R']['recall']>=.4,
                beats_midpoint=b['R']['f1']-b['M']['f1']>=.1,
                fixed_floor=b['R']['f1']-b['F']['f1']>=-.02,
                robust=s['R']['f1']-b['R']['f1']>=-.05,
                beats_fixed=main['delta']>=.05,
                interval=main['interval'][0]>0,
                leave=min(main['leave'])>0,
                all_views=all(r['methods']['R']['f1']>r['methods']['F']['f1'] for r in byview['bias'].values()))
    veto={}
    for k in byview:
        z=pooled[k]['methods']
        r,v=z['R'],z['V']
        checks[k+'_risk']=r['pred']>0 and r['lane_fraction']<=.02
        veto[k+'_risk']=r['lane']>0 and 2*v['lane']<=r['lane']
        veto[k+'_recall']=v['recall']-r['recall']>=-.03
    result.update(views=byview,paired=compare,criteria=checks,veto=veto,
                  decision={'R':all(checks.values()),'V':all(veto.values())})
    return result
