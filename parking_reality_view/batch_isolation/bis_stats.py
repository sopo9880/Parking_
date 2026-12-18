from collections import Counter
A=('O','S','M','B','H')
def ratio(v):return 2*v['paired']/(v['first']+v['other']) if v['first']+v['other'] else 1.
def calc(d):
 out={}
 for k,ls in list((k,[v]) for k,v in d['public'].items())+[('all',list(d['public'].values()))]:
    met={}
    for a in A:
        z=Counter()
        for r in ls:z.update(r['m'][a])
        met[a]=dict(**z,f50=2*z['t50']/(z['pred']+z['gt']),f75=2*z['t75']/(z['pred']+z['gt']))
    stab={}
    for a in 'MBH':
        z=Counter()
        for r in ls:z.update(r['stab'][a])
        stab[a]=dict(**z,stable=ratio(z),flip=(z['only_first']+z['only_other'])/met[a]['gt'])
    out[k]=dict(m=met,stab=stab)
 f={k:dict(**a,stable=ratio(a)) for k,a in d['site'].items()};x=out['all'];h=x['m']['H'];s=x['stab']['H'];t=d['bench'];bars=[s['n']==108 and f['H']['n']==72 and d['shape_checks'],s['stable']>=.995 and s['count_changed']<=1,f['H']['stable']>=.995 and f['H']['count_changed']<=1,h['f50']>=x['m']['M']['f50']-.01,all(z['m']['H']['f75']>=z['m']['M']['f75']-.02 for k,z in out.items() if k!='all'),t['H']['p95']<=1.25*t['M']['p95'] and h['f50']>=x['m']['O']['f50']-.05];return dict(public=out,site=f,criteria=bars)

