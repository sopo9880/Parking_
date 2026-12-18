import numpy as np
def calc(d):
 by={};rng=np.random.default_rng(8711);bs=rng.integers(0,12,(20000,12));ci={}
 for c in 'NS':
    sites=[d['scenes'][str(i)][c] for i in sorted(map(int,d['scenes']))];by[c]={};prs={}
    for k in 'UFICQ':
        raw=[v[k] for v in sites];prs[k]=np.array([v['hits']/max(1,v['reports']) for v in raw]);by[c][k]=dict(prec=float(prs[k].mean()),rec=float(np.mean([v['hits']/g['moving'] for v,g in zip(raw,sites)])),fp=float(np.mean([v['false_slow']/g['slow'] for v,g in zip(raw,sites)])),hits=sum(v['hits'] for v in raw),reports=sum(v['reports'] for v in raw),false_slow=sum(v['false_slow'] for v in raw))
    ci[c]=np.percentile((prs['C']-prs['Q'])[bs].mean(1),[2.5,97.5]).tolist()
 s=by['S'];n=by['N'];v=s['C'];checks=[v['fp']<=.01,v['rec']>=.80*s['U']['rec'],v['prec']>=.10,n['C']['rec']>=.95*n['U']['rec'],v['prec']>=s['Q']['prec']+.02,v['fp']<s['I']['fp'] and v['rec']>=.90*s['I']['rec']]
 return dict(by=by,ci=ci,criteria=checks,passed=sum(checks))
