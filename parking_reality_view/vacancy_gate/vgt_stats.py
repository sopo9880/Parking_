from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'reports/vacancy-gate'
def precision(z):return z['empty']/z['reports'] if z['reports'] else None
def calc(d):
    groups=d['groups'];result={}
    for k in ('B','T','V','U','Q'):
        vals=[g['methods'][k] for g in groups.values()];tot={a:sum(z[a] for z in vals) for a in vals[0]};p=precision(tot)
        result[k]=dict(total=tot,precision=p,phantom=(tot['phantom']/tot['reports'] if tot['reports'] else None),recall=tot['empty']/sum(g['empty_truth'] for g in groups.values()))
    b,u,q=[result[k] for k in ('B','U','Q')]
    win=sum(1 for g in groups.values() if precision(g['methods']['U']) is not None and precision(g['methods']['Q']) is not None and precision(g['methods']['U'])>precision(g['methods']['Q']))
    ok=[u['precision'] is not None and b['precision'] is not None and u['precision']-b['precision']>=.1,u['precision'] is not None and q['precision'] is not None and u['precision']-q['precision']>=.05,u['total']['empty']>=.6*b['total']['empty'] and b['total']['empty']>0,u['phantom'] is not None and q['phantom'] is not None and u['phantom']-q['phantom']<=-.05,win>=4,d['mismatches']==0]
    return dict(methods=result,criteria=ok,n_pass=sum(ok),wins=win)

