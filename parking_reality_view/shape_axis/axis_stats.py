def summary(d):
    site={g:{t:{k:{'n':z['n'],'hit15':z['hit15']/max(1,z['n']),'mae':z['sum_deg']/max(1,z['n'])} for k,z in m.items()} for t,m in row['scores'].items()} for g,row in d['sites'].items()}
    keys=next(iter(site.values()))
    macro={t:{k:{m:sum(row[t][k][m] for row in site.values())/len(site) for m in ('mae','hit15')} for k in data} for t,data in keys.items()};b=macro['bay'];s=b['L']
    c=[s['hit15']>=.65,s['hit15']>=b['S']['hit15']+.10,s['hit15']>=b['G']['hit15']+.03,all(row['bay']['L']['hit15']>=row['bay']['G']['hit15']-.05 for row in site.values()),s['mae']<=20,all(row['bay']['L']['n']>=30 for row in site.values())]
    return dict(macro=macro,sites=site,criteria=c,passed=sum(c))
