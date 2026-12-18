import numpy as np
from collections import Counter
def calc(d):
 out={};g=d['data']
 for key,rs in g.items():
    base={}
    for m in 'ZABV':
        errors=[abs((r['hat'][m]-r['truth_shift'])/5) for r in rs if r['hat'][m] is not None];t=Counter()
        for r in rs:t.update(r['m'][m])
        z=t['tp'];n=t['truth'];p=t['pred']
        base[m]=dict(response=len(errors),mae=float(np.mean(errors)) if errors else None,med=float(np.median(errors)) if errors else None,p90=float(np.quantile(errors,.9)) if errors else None,over06=sum(v>.60+1e-12 for v in errors),truth=n,pred=p,tp=z,recall=z/n if n else None,precision=z/p if p else None,f1=2*z/(p+n) if p+n else None)
    out[key]=base
 both=g['4-loss']+g['4-lead'];h=[r for r in both if r['hat']['V'] is not None];delta=[abs((r['hat']['A']-r['truth_shift'])/5)-abs((r['hat']['B']-r['truth_shift'])/5) for r in both if r['hat']['A'] is not None and r['hat']['B'] is not None];er=[abs((r['hat']['V']-r['truth_shift'])/5) for r in h];sums={m:Counter() for m in 'ZV'}
 for r in both:
    for m,t in sums.items():t.update(r['m'][m])
 def rate(a,b):return a/b if b else 0.
 a,b=sums['V'],sums['Z'];baseline=out['4-zero']['V'];rev=out['4-reverse'];good=[len(h)>=18 and min(out[k]['V']['response'] for k in ('4-loss','4-lead'))>=9,bool(er and np.median(er)<=.4 and np.quantile(er,.9)<=1),bool(len(delta)>=12 and np.mean(delta)>=.2),rate(a['tp'],a['truth'])-rate(b['tp'],b['truth'])>=.05 and rate(a['tp'],a['pred'])>=.95,baseline['over06']==0 and baseline['response']>=9,rev['V']['f1'] is not None and rev['Z']['f1'] is not None and rev['V']['f1']>=rev['Z']['f1']-.02]
 return dict(by=out,criteria=[bool(x) for x in good],nonzero=dict(response=len(er),median=float(np.median(er)) if er else None,p90=float(np.quantile(er,.9)) if er else None,paired_comparisons=len(delta),mae_AB_gain=float(np.mean(delta)) if delta else None,heldout={m:dict(a) for m,a in sums.items()}))

