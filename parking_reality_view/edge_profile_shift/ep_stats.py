def calc(d):
 tab=d['by'];rates={}
 for st,arms in tab.items():
    def rate(k,kinds):
        den=sum(arms[a][k]['count'] for a in kinds);return sum(arms[a][k]['ok'] for a in kinds)/den
    rates[st]={k:{'pos':rate(k,'PH'),'independent':rate(k,'FB'),'none':rate(k,'N'),'all':rate(k,'NPHFB')} for k in 'ZTEDG'}
 def total(k):return sum(v['ok'] for a in tab.values() for c,ms in a.items() if c in ('N','P','H','F','B') for l,v in ms.items() if l==k)
 neg=[a[s]['G'] for a in tab.values() for s in ('flat','mosaic')];r=rates;cd=tab['CNR']['equiv']['G'];checks=[all(x['G']['pos']>=.9 for x in r.values()),all(x['G']['independent']>=.8 for x in r.values()),all(x['G']['none']>=.95 for x in r.values()),total('D')>=.9*total('E'),sum(x['ans'] for x in neg)<=.05*sum(x['count'] for x in neg),cd['ok']>=.5*cd['count']]
 return dict(rates=rates,criteria=checks,passed=sum(checks))

