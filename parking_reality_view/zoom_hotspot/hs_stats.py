def calc(d):
 out={}
 for g,ms in d['by'].items():
    site='CNR' if g.startswith('cam') else g
    if site not in out:out[site]={k:{} for k in ms}
    for k,v in ms.items():
        for n,y in v.items():out[site][k][n]=out[site][k].get(n,0)+y
 total=lambda k:sum(v[k]['tp'] for v in out.values());p=out['pucpr'];w=p['P'];checks=[w['tp']>=1.3*p['B']['tp'],total('P')>=1.15*total('B'),total('P')>=1.1*total('X'),total('P')>=total('Y'),w['tp']>=.7*p['O']['tp'],all(ms['P']['err']<=ms['H']['err']+.15*ms['H']['n'] and ms['P']['tp']>=.9*ms['P']['add'] for ms in out.values())]
 return dict(by=out,criteria=checks,passed=sum(checks))

