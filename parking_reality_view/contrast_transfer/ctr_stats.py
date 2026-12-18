from collections import Counter,defaultdict
import math,random
A='ORCG'
def f(z,t='t50'):return 2*z[t]/(z['pred']+z['gt']) if z['pred']+z['gt'] else 0
def pool(rows):
    z={}
    for a in A:
        q=Counter()
        for v in rows:q.update(v['m'][a])
        z[a]=dict(**q,f50=f(q),f75=f(q,'t75'))
    ch=Counter()
    for v in rows:ch.update(v['change'])
    return dict(m=z,change=dict(ch),n=sum(i['n'] for i in rows))
def delta(t,base='O',key='f50'):return t['m']['C'][key]-t['m'][base][key]
def percentile(seq,r):
    arr=sorted(seq);v=(len(arr)-1)*r;k=int(v);return arr[k]+(v-k)*(arr[math.ceil(v)]-arr[k])
def bootstrap(rows):
    site=defaultdict(lambda:defaultdict(list))
    for r in rows:site[r['ds']][r['group']].append(r)
    units=[[pool(g)['m'] for _,g in sorted(v.items())] for k,v in sorted(site.items())];rng=random.Random(6412);vs=[]
    for _ in range(2000):
        pairs=[gru[rng.randrange(len(gru))] for gru in units for j in range(len(gru))]
        def m(a):return 2*sum(q[a]['t50'] for q in pairs)/sum(q[a]['pred']+q[a]['gt'] for q in pairs)
        vs.append(m('C')-m('O'))
    return [percentile(vs,r) for r in (.025,.975)]
def calc(d):
    r=d['rows'];ds=sorted(set(v['ds'] for v in r));q={k:{b:pool([v for v in r if (k=='all' or v['ds']==k) and (b=='all' or v['band']==b)]) for b in ['all','low','mid','high']} for k in ['all']+ds};ci=bootstrap(r)
    t=q['all']['all']['m'];bars=[len(ds)==2 and d['unique']==192 and q['all']['all']['n']==192 and all(q[k]['all']['n']==96 for k in ds),all(delta(q[k]['all'])>=.01 for k in ds),ci[0]>0,all(delta(q[k]['all'],'R')>=.01 for k in ds),all(delta(q[k]['low'])-delta(q[k]['high'])>=.01 for k in ds),all(delta(q[k]['all'],key='f75')>=-.01 for k in ds) and t['C']['pred']-t['C']['t50']<=1.05*(t['O']['pred']-t['O']['t50'])]
    return dict(groups=q,ci=ci,criteria=bars)

