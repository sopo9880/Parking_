from collections import Counter
M='OSPMA'
def calc(d):
 out={}
 for k,li in list((g,[v]) for g,v in d['data'].items())+[('all',list(d['data'].values()))]:
    c=Counter();m={t:Counter() for t in M}
    for v in li:
        c.update(v['ctx'])
        for t in M:m[t].update(v['m'][t])
    z={t:dict(f50=2*a['hits50']/(a['gt']+a['pred']),f75=2*a['hits75']/(a['gt']+a['pred']),**a) for t,a in m.items()}
    out[k]=dict(ctx=dict(c),m=z,stability=2*c['paired']/(m['M']['pred']+m['A']['pred']),flip=(c['onlyM']+c['onlyA'])/m['M']['gt'])
 a=out['all'];o=a['m'];bars=[d['calls']==468 and d['unique']==108 and a['ctx']['used']>=100,o['M']['f50']>=o['O']['f50']-.02,o['M']['f50']>=o['S']['f50']-.01,a['stability']>=.95,a['flip']<=.01,all(z['m']['M']['f75']>=z['m']['P']['f75']-.02 for k,z in out.items() if k!='all')];return dict(by=out,criteria=bars)

