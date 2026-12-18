from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'reports/recent-layout'
def f(z):return 2*z['tp']/(z['truth']+z['pred']) if z['truth']+z['pred'] else 0
def pr(z):return z['empty']/z['said'] if z['said'] else None
def calc(d):
    gs=d['groups'];res={}
    for k in ('O','R','G','GR','AO','AR'):
        ls=[g['methods'][k] for g in gs.values()];t={i:sum(a[i] for a in ls) for i in ls[0]}
        res[k]=dict(total=t,macro=sum(f(a) for a in ls)/len(ls),pooled=f(t),empty_precision=pr(t),by_camera={g:f(z['methods'][k]) for g,z in gs.items()})
    a,b,r=[res[k] for k in ('O','G','R')];choices={x:sum(z['choice']==x for z in gs.values()) for x in ('O','R','U')}
    ok=[b['macro']-a['macro']>=.05,b['by_camera']['ufpr04']-a['by_camera']['ufpr04']>=.10,a['empty_precision'] is not None and b['empty_precision'] is not None and b['empty_precision']-a['empty_precision']>=.05,a['total']['empty']>0 and b['total']['empty']>=.9*a['total']['empty'],b['macro']-r['macro']>=-.01 and choices['O']+choices['U']>0,d['differences']==0]
    return dict(methods=res,criteria=ok,n_pass=sum(ok),choices=choices)

