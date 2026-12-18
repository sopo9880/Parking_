from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'reports/registered-map'
def f(z):return 2*z['tp']/(z['pred']+z['truth']) if z['pred']+z['truth'] else 0.
def summarize(d):
    out={}
    for mode in ('raw','shift','broken'):
        out[mode]={}
        for k in ('I','D','G','W','WF'):
            ls=[v[mode][k] for v in d['cameras'].values()]
            s={a:sum(z[a] for z in ls) for a in tuple(ls[0])}
            out[mode][k]=dict(total=s,macro_f1=(None if mode=='broken' else sum(map(f,ls))/len(ls)))
    a=out['raw'];b=out['shift'];u=d['cameras']['ufpr04']['raw']
    ok=[a['W']['macro_f1']-a['I']['macro_f1']>=-.01,f(u['W'])-f(u['I'])>=.03,b['W']['macro_f1']-b['I']['macro_f1']>=.05,out['broken']['W']['total']['approved']<=1,a['W']['total']['approved']/a['W']['total']['offered']>=.80,b['W']['macro_f1']-b['D']['macro_f1']>=-.02]
    return dict(modes=out,criteria=ok,n_pass=sum(ok))

