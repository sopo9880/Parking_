from collections import Counter
M='OGCSD'
def calc(d):
 by={}
 for g in ('day','night','all'):
    rows=[d['groups'][g]] if g!='all' else list(d['groups'].values());q={}
    for m in M:
        a=Counter()
        for r in rows:a.update(r['m'][m])
        n=a['pred']+a['gt'];q[m]=dict(f50=2*a['hits50']/n if n else 1,f75=2*a['hits75']/n if n else 1,small50=a['smallhits50']/a['small'] if a['small'] else None,fp=a['pred']-a['hits50'],mae=a['abs_err']/a['n'],gained=a['gain50'],lost=a['loss50'],n=a['n'],gt=a['gt'],pred=a['pred'],hits=a['hits50'])
    by[g]=q
 n=by['night'];v=by['day'];a=by['all'];bars=[d['calls']==568 and v['O']['n']==112 and n['O']['n']==30,n['S']['f50']>=n['O']['f50']+.03,n['S']['f75']>=n['O']['f75']+.02,v['S']['f50']>=v['O']['f50']-.01,n['S']['f50']>=max(n['G']['f50'],n['C']['f50'])+.01,a['D']['f50']>=a['O']['f50']+.01 and all(by[k]['D']['fp']<=1.05*by[k]['O']['fp'] for k in ('day','night'))]
 return dict(by=by,criteria=bars)

