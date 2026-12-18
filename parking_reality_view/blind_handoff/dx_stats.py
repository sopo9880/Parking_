from collections import Counter
def scores(z):
    p,n,t=z['pred'],z['truth'],z['tp'];return dict(precision=t/p if p else None,recall=t/n if n else None,f1=2*t/(p+n) if p+n else None,amb_recall=z['amb_tp']/z['amb_true'] if z['amb_true'] else None)
def calc(d):
    tot={};s={}
    for key,folds in d['data'].items():
        tot[key]={}
        for arm in 'TDVU':
            q=Counter()
            for fold in folds.values():
                for z in fold:q.update(z[arm])
            tot[key][arm]=dict(q)
        s[key]={a:scores(z) for a,z in tot[key].items()}
    n=s['4-clean'];b=tot['4-clean']['U'];u=n['U'];w=s['4-shift']['U'];ge=lambda a,b:a is not None and a>=b
    bars=[b['truth']>=50 and b['amb']>=15,n['V']['f1'] is not None and n['T']['f1'] is not None and n['V']['f1']>=n['T']['f1']+.05,n['D']['f1'] is not None and n['V']['f1'] is not None and n['V']['f1']>=n['D']['f1']+.03,ge(u['precision'],.95) and ge(u['recall'],.8),b['amb_true']>=10 and ge(u['amb_recall'],.7),ge(w['precision'],.9) and ge(w['recall'],.7)]
    return dict(totals=tot,scores=s,criteria=bars)

