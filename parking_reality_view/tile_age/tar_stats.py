from collections import Counter
ARMS='UQPJFL';METH='XDRM'
def empty():return {k:{m:dict(n=0,identified=0,wrong=0,silent=0) for m in METH} for k in ARMS}
def add(out,arms,j):
    for k,mm in arms.items():
        for m,answer in mm.items():
            y=out[k][m];y['n']+=1;y['silent']+=int(answer<0);y['identified']+=int(answer>=0 and k in 'PJ' and answer==j);y['wrong']+=int(answer>=0 and not(k in 'PJ' and answer==j))
def calc(d):
    t={};q={}
    for k,rows in d['groups'].items():
        z=empty()
        for a in ARMS:
            for m in METH:
                c=Counter()
                for r in rows:c.update(r['arms'][a][m])
                z[a][m]=dict(c)
        t[k]=z;sel=lambda a,m,f:z[a][m][f]/z[a][m]['n']
        q[k]={m:dict(P=sel('P',m,'identified'),J=sel('J',m,'identified'),N=(sel('U',m,'wrong')+sel('Q',m,'wrong'))/2,F=sel('F',m,'wrong'),L=sel('L',m,'wrong')) for m in METH}
    den={k:sum(x['n'] for x in li) for k,li in d['groups'].items()};bal={k:[sum(z['location'][i] for z in li) for i in range(4)] for k,li in d['groups'].items()}
    bars=[den==dict(epfl=300,field=123) and all(max(y)-min(y)<=1 for y in bal.values()),all(x['M']['P']>=.95 for x in q.values()),all(x['M']['J']>=.8 for x in q.values()),all(x['M']['N']<=.02 for x in q.values()),all(max(x['M']['L'],x['M']['F'])<=.05 for x in q.values()),all(x['M']['J']-x['D']['J']>=.05 and x['M']['N']-x['D']['N']<=.02 for x in q.values())]
    return dict(totals=t,rates=q,criteria=bars,location=bal)

