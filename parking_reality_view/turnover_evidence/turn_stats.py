def f1(d):return 2*(d['new_tp']+d['gone_tp'])/max(1,d['new_pred']+d['gone_pred']+d['new_truth']+d['gone_truth'])
def calc(d):
 z={};ctx={}
 for cam,rec in d['cameras'].items():
    for k,q in rec['methods'].items():
        u=z.setdefault(k,{});
        for n,v in q.items():u[n]=u.get(n,0)+v
    for n,v in rec['ctx'].items():ctx[n]=ctx.get(n,0)+v
 valid=[a['ctx'] for a in d['cameras'].values() if a['ctx']['n']];ctx['elapsed_min']=min((q['elapsed_min'] for q in valid),default=0);ctx['elapsed_max']=max((q['elapsed_max'] for q in valid),default=0)
 g,v,r,n=(z[k] for k in 'GVRD');plus=v['new_pred']+v['gone_pred']-g['new_pred']-g['gone_pred'];net=v['new_tp']+v['gone_tp']-g['new_tp']-g['gone_tp'];checks=[ctx['n']>=50 and ctx['both']>=10,f1(v)-f1(g)>=.03,f1(v)-f1(r)>=.02,g['err']>0 and v['err']<=.90*g['err'],v['exact']-n['exact']>=.05*ctx['n'] and ctx['n']>0,plus>0 and net>=.6*plus];return dict(criteria=checks,passed=sum(checks),total=z,ctx=ctx,f1={k:f1(z[k]) for k in 'GVR'},additional=[net,plus])

