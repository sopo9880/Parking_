"""Recompute all published summary results using only the standard library."""
from collections import Counter,defaultdict
from pathlib import Path
import math,json,random,sys
OUT=Path(__file__).resolve().parents[1]/'reports'/'snapshot-coherence'
def quant(h,p=.9):
    target=math.ceil(sum(h.values())*p);acc=0
    for k,v in sorted(h.items(),key=lambda i:int(i[0])):
        acc+=v
        if acc>=target:return int(k)
    return None
def combine(rows):
    out={}
    for m in "ANEB":
        groups=[r['methods'][m] for r in rows];sk=Counter();age=Counter();dist=Counter()
        for r,g in zip(rows,groups):
            sk.update(g['actual_skew']);age.update(g['actual_age']);dist.update(r['matched'].get(m,{}))
        n=sum(g['queries'] for g in groups);ok=sum(g['reports'] for g in groups)
        out[m]=dict(queries=n,reports=ok,coverage=round(100*ok/n,3),over1=sum(v for k,v in sk.items() if int(k)>1),
                    hidden=sum(g['hidden_skew'] for g in groups),age90=quant(age),skew90=quant(sk),
                    pair_obs=sum(dist.values()),distance90_cm=quant(dist))
    return out
def summaries(stage):
    j=json.loads((OUT/(stage+'-counts.json')).read_text());rows=j['rows']
    results={r:combine([a for a in rows if a['regime']==r]) for r in ('steady','jitter','burst','outage','clock')}
    prim=[a for a in rows if a['regime'] in ('jitter','burst')];core=combine(prim);results['primary']=core
    n,e,b=(core[m] for m in 'NEB')
    criteria=[b['over1']==0,b['reports']>=.9*n['reports'],b['coverage']-e['coverage']>=3,
              b['distance90_cm']<=.8*n['distance90_cm'],b['age90']<=n['age90']+2]
    by=defaultdict(list)
    for r in prim:by[r['scene']].append(r)
    vectors=[(sum(v['methods']['B']['reports']-v['methods']['E']['reports'] for v in rs),sum(v['methods']['B']['queries'] for v in rs)) for rs in by.values()]
    rng=random.Random(28013);vals=[]
    for i in range(2000):
        z=rng.choices(vectors,k=len(vectors));vals.append(100*sum(x for x,_ in z)/sum(y for _,y in z))
    vals.sort()
    return dict(regimes=results,criteria=criteria,clip_ci_B_minus_E_pp=[round(vals[49],3),round(vals[1949],3)],decisions_rechecked=j['decisions_rechecked'])
if __name__=='__main__':
    for s in sys.argv[1:]:
        j=summaries(s);p=OUT/(s+'-summary.json');txt=json.dumps(j,sort_keys=True,indent=1)+'\n'
        if p.exists():assert json.loads(p.read_text())==j
        else:p.write_text(txt,encoding='utf-8')
        print(s,json.dumps(j['regimes']['primary']),j['criteria'],j['clip_ci_B_minus_E_pp'],j['decisions_rechecked'])
