from collections import Counter
def summary(d):
    by=d['cameras'];ctx=Counter();metrics={m:[0,0,0] for m in ['N','E','M','X','O','1','2','3']}
    for v in by.values():
        ctx.update(v['ctx'])
        for m,a in metrics.items():
            for j,x in enumerate(v['measures'][m]):a[j]+=x
    T=sum(metrics['N'][:2]);n=ctx['n'];ratios={m:sum(a[:2])/T for m,a in metrics.items()};exact={m:a[2]/n for m,a in metrics.items()};ratios['L']=sum(ratios[m] for m in '123')/3;exact['L']=sum(exact[m] for m in '123')/3
    gain=(ratios['X']-ratios['E'])/(ratios['O']-ratios['E']) if ratios['O']!=ratios['E'] else None
    bars=[n>=100 and min(s['ctx']['n'] for s in by.values())>=5,ratios['X']-ratios['E']>=.10,ratios['X']-ratios['M']>=.03,ratios['X']-ratios['L']>=.02,gain is not None and gain>=.8,exact['X']-exact['M']>=.05]
    return dict(ctx=dict(ctx),measures=metrics,recall=ratios,exact=exact,oracle_gain=gain,criteria=bars)

