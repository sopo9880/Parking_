def calc(d):
 tab={};sets={'CNR':[g for g in d['by'] if g!='ufpr05'],'PKLot':['ufpr05']}
 for site,groups in sets.items():
    tab[site]={}
    for arm in d['by'][groups[0]]:
        tab[site][arm]={k:{n:sum(d['by'][g][arm][k][n] for g in groups) for n in ('ok','ans','count')} for k in 'UTSA'}
 def ratio(st,k,arms,field='ok'):
    return sum(tab[st][a][k][field] for a in arms)/sum(tab[st][a][k]['count'] for a in arms)
 neg=[ms['S'] for t in tab.values() for a,ms in t.items() if a in ('flat','mosaic')];g=tab['CNR']['eq']['S'];checks=[all(ratio(st,'S','P')>=.95 for st in sets),all(ratio(st,'S','FB')>=.85 for st in sets),all(ratio(st,'S','FB')>=ratio(st,'T','FB')+.1 for st in sets),all(ratio(st,'S','FB')>=.9*ratio(st,'A','FB') for st in sets),sum(v['ans'] for v in neg)<=.05*sum(v['count'] for v in neg),g['ok']>=.70*g['count']]
 return dict(by=tab,criteria=checks,passed=sum(checks))

