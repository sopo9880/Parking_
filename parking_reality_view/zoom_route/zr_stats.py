def calc(d):
 data=d['by'];out={}
 for g in data:
    site='CNR' if g.startswith('cam') else g
    if site not in out:out[site]={k:{} for k in data[g]}
    for k,v in data[g].items():
        for n,y in v.items():out[site][k][n]=out[site][k].get(n,0)+y
 p=out['pucpr'];total=lambda k:sum(v[k]['tp'] for v in out.values());w=p['W']['tp'];checks=[w>=1.5*p['B']['tp'],w>=.4*p['F']['tp'],total('W')>=1.1*total('Y'),total('W')>=total('D'),all(x['W']['tp']>=.90*x['W']['add'] for x in out.values() if x['W']['add']),all(x['W']['err']<=x['H']['err']+.15*x['W']['n'] for x in out.values())]
 return dict(by=out,criteria=checks,passed=sum(checks))

