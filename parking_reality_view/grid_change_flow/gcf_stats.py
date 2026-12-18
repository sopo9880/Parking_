from collections import Counter
M=('G','Q','F','J')
def counts(v,a,b):
    x,y=v;p=x-a;q=y-b
    return dict(exact=int(p==0 and q==0),ap=x,dp=y,ae_a=abs(p),ae_d=abs(q),over=max(p,0)+max(q,0),under=max(-p,0)+max(-q,0),unchanged_false=int(a+b==0 and x+y>0))
def calc(d):
    c=Counter();t={m+v:Counter() for m in ('box','gt') for v in M};cams=d['cameras']
    for v in cams.values():
        c.update(v['ctx'])
        for k,a in t.items():a.update(v['m'][k])
    n=c['n'];err={k:(a['ae_a']+a['ae_d'])/n for k,a in t.items()};exact={k:a['exact']/n for k,a in t.items()};null=t['boxJ']['unchanged_false']/c['unchanged'] if c['unchanged'] else None
    bar=[len(cams)==8 and n>=600 and min(v['ctx']['n'] for v in cams.values())>=20,err['boxJ']<=.9*err['boxG'],err['boxJ']<=.9*err['boxF'],exact['boxJ']>=exact['boxG']+.05,c['unchanged']>=30 and null is not None and null<=.1,err['gtJ']<=.9*err['gtG']]
    return dict(ctx=dict(c),metrics={k:dict(a) for k,a in t.items()},error=err,exact=exact,unchanged_false_rate=null,criteria=bar)

