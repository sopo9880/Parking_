from collections import Counter
import numpy as np
A='CBHEMT';K=('own','other','multi','outside','absent')
def pool(rows):
 z=Counter();s={a:Counter() for a in A};joint=Counter()
 for r in rows:
    z.update(r['counts']);joint.update(r['joint'])
    for a in A:s[a].update(r['methods'][a])
 m=z['matched'];e=z['eligible']
 for a in A:
    q=s[a];assert sum(q[k] for k in K)==m;q['conditional']=q['own']/max(m,1);q['overall']=q['own']/max(e,1);q['wrong']=q['other']/max(m,1)
 return dict(counts=dict(z),methods={a:dict(v) for a,v in s.items()},joint=dict(joint))
def calc(d):
 ds=sorted(d['photos']);res={k:pool(v) for k,v in d['photos'].items()};res['all']=pool([r for v in d['photos'].values() for r in v]);rng=np.random.default_rng(1171);a=np.zeros((2000,2),int)
 for k in ds:
    x=np.array([[r['methods']['E']['own']-r['methods']['C']['own'],r['counts'].get('matched',0)]for r in d['photos'][k]],int);i=rng.integers(0,len(x),(2000,len(x)));a+=x[i].sum(axis=1)
 ci=np.quantile(a[:,0]/a[:,1],[.025,.975]).tolist();ss=[res[k]['methods'] for k in ds];j=res['all']['joint']
 g=[len(ds)==2 and all(res[k]['counts']['frame']==64 and not res[k]['counts'].get('missing_frame',0) for k in ds) and d['checks']>0,all(x['E']['conditional']>=x['C']['conditional']-.01 for x in ss),ci[0]>-.01,all(x['E']['overall']>=x['C']['overall']-.01 for x in ss),all(x['E']['wrong']<=x['C']['wrong']+.01 for x in ss),all(x['T']['conditional']>=x['C']['conditional']-.01 for x in ss) and j['T_only']>=j['neither']]
 return dict(groups=res,ci=ci,criteria=g)

