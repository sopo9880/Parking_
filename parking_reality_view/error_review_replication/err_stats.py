import math
def p95(hist):
 hist={int(k):v for k,v in hist.items()};n=sum(hist.values());r=math.ceil(n*.95)
 for k in sorted(hist):
    r-=hist[k]
    if r<=0:return k
def calc(d):
 groups=d['groups'];use={k:g for k,g in groups.items() if g['F']['errors']};ap={a:sum(g[a]['ap']for g in use.values())/len(use) for a in 'FTE'};hits={a:sum(g[a]['hits']for g in groups.values()) for a in 'FTE'};nums={a:p95(d['burden'][a]) for a in 'FTE'}
 v=[sum(g['F']['errors']>=10 for g in groups.values())>=8,ap['T']-ap['F']>=.05,sum(g['T']['ap']>=g['F']['ap'] for g in use.values())>=.75*len(use),hits['T']-hits['F']>=10,all(g['T']['hits']-g['F']['hits']>=-2 for g in groups.values()),nums['T']<=nums['F']+1]
 return dict(macro_ap=ap,hits=hits,p95=nums,criteria=v)
