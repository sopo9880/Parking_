from collections import Counter
A='OFUHI'
def calc(d):
 out={}
 for k in list(d['buckets'])+['all']:
    vv=list(d['buckets'].values()) if k=='all' else [d['buckets'][k]];met={};diag=Counter()
    for v in vv:diag.update(v['diag'])
    for a in A:
        z=Counter()
        for v in vv:z.update(v['m'][a])
        met[a]=dict(**z,f50=2*z['t50']/(z['gt']+z['pred']),f75=2*z['t75']/(z['gt']+z['pred']),precision=z['t50']/max(1,z['pred']),recall=z['t50']/z['gt'])
    dd=met['U']['pred']-met['O']['pred'];dt=met['U']['t50']-met['O']['t50'];out[k]=dict(m=met,diag=dict(diag),extra_tp=dt,extra_fp=dd-dt,extra_precision=dt/dd if dd else 0.0,stability=2*diag['same75']/max(1,met['O']['pred']+met['F']['pred']))
 g=out['all']['m'];v=[z for k,z in out.items() if k!='all'];pct=d['times']
 bars=[len(v)==2 and all(z['m']['O']['n']==96 for z in v) and sum(d['shapes'].values())==192,all(z['m']['U']['f50']-z['m']['O']['f50']>=.01 for z in v),all(z['extra_precision']>=.8 for z in v),g['U']['f50']>=g['H']['f50']-.01 and all(z['m']['U']['f75']>=z['m']['H']['f75']-.02 for z in v),all(z['m']['I']['precision']>=z['m']['O']['precision'] and z['m']['I']['t50']>=.90*z['m']['O']['t50'] for z in v),pct['U']['p95']<=1.25*pct['H']['p95'] and all(z['extra_tp']>0 for z in v)]
 return dict(groups=out,criteria=bars)

