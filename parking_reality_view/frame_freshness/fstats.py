from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'reports/frame-freshness'
def summary(d):
    agg={}
    for m in 'BDRS':
        merged={}
        for a in 'LEJQ':
            v={}
            for cam in d['cameras'].values():
                for k,val in cam[m][a].items():v[k]=v.get(k,0)+val
            merged[a]=v
        norm=sum(merged[a]['alerts'] for a in 'LQ')/sum(merged[a]['samples'] for a in 'LQ')
        rec=sum(merged[a]['recover'] for a in 'EJ')/sum(merged[a]['recover_n'] for a in 'EJ')
        agg[m]=dict(tables=merged,normal=norm,recovery=rec,E=merged['E']['eligible']/merged['E']['eligible_n'],J=merged['J']['eligible']/merged['J']['eligible_n'])
    r=agg['R'];u=agg['D'];ok=[r['E']>=.9,r['J']>=.9,r['normal']<=.01,r['recovery']<=.01,r['J']-u['J']>=.05 and r['normal']-u['normal']<=.005]
    return dict(methods=agg,criteria=ok,n_pass=sum(ok))
