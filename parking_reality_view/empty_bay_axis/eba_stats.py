def calc(d):
    stat={};alln={}
    for k in 'DNHTQ':
        counts=[s['methods'][k] for s in d['sites'].values()];sig=lambda n:sum(c[n] for c in counts);pr=sum(c['ok']/max(1,c['reported']) for c in counts)/len(counts);re=sum(c['ok']/max(1,c['possible']) for c in counts)/len(counts)
        stat[k]=dict(precision=pr,recall=re,reported=sig('reported'),ok=sig('ok'),possible=sig('possible'),pooled_precision=sig('ok')/max(1,sig('reported')),pooled_recall=sig('ok')/sig('possible'))
    h,t,q=[stat[k] for k in 'HTQ'];crit=[t['precision']>=.7,t['precision']>=h['precision']+.10,t['precision']>=q['precision']+.05,t['recall']>=.70*h['recall'],all(s['methods']['T']['ok']>=.45*max(1,s['methods']['T']['reported']) for s in d['sites'].values()),t['reported']>=.3*h['reported']]
    return dict(methods=stat,criteria=crit,passed=sum(crit))
