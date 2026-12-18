from pathlib import Path
from statistics import mean
OUT=Path(__file__).resolve().parents[1]/'reports/bay-anchor'
def summary(d):
    cams={};stats=('uc','any','multi','none','wrong','dist')
    for g,z in d['cameras'].items():
        n=z['counts'];den=n['eligible'];mt=n['matched'];table={}
        assert mt+ n.get('undetected',0)==den
        for k,a in z['methods'].items():
            assert a['uc']+a['multi']+a['none']+a['wrong']==mt and a['uc']<=a['any']<=mt
            table[k]=dict(uc=100*a['uc']/den,any=100*a['any']/den,multi=100*a['multi']/mt,none=100*a['none']/mt,wrong=100*a['wrong']/mt,dist=sum(a['median_bounds'])/2)
        cams[g]=dict(counts=n,table=table)
    zs=[cams['cam'+str(i)] for i in range(2,10)];mac={k:{j:mean(z['table'][k][j] for z in zs) for j in stats} for k in 'CFKM'}
    def margin(t):return t['M']['uc']-max(t[k]['uc'] for k in 'CFK')
    tg=[cams[g]['table'] for g in ('pucpr','ufpr04')]
    dif=[margin(mac),100*(1-mac['M']['dist']/mac['K']['dist']),sum(z['table']['M']['uc']>z['table']['K']['uc'] for z in zs),[margin(t) for t in tg],mac['M']['multi']-mac['K']['multi']]
    ok=[dif[0]>=2,dif[1]>=10,dif[2]>=6,min(dif[3])>=-1,dif[4]<=1]
    def clean(d):
        if isinstance(d,dict):return {k:clean(v) for k,v in d.items()}
        if isinstance(d,list):return [clean(v) for v in d]
        return round(d,5) if isinstance(d,float) else d
    return clean(dict(cameras=cams,macro=mac,gates={'passed':sum(ok),'tests':ok,'observed':dif}))

