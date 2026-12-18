from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'reports/bay-heatmap'
def summ(d):
    out={}
    for k in ('S','H','M','MH'):
        acc=[g['methods'][k] for g in d['groups'].values()]
        pr=lambda a:a['tp']/a['pred'] if a['pred'] else 0
        f=lambda a:2*a['tp']/(a['pred']+a['truth']) if a['pred']+a['truth'] else 0
        all={z:sum(a[z] for a in acc) for z in ('tp','pred','truth','never_tp','never')}
        out[k]={'macro_f1':sum(map(f,acc))/len(acc),'macro_precision':sum(map(pr,acc))/len(acc),'pooled_f1':f(all),'never_recall':all['never_tp']/all['never'] if all['never'] else None,'total':all}
    h,m,mh,s=[out[k] for k in ('H','M','MH','S')]
    wins=sum(f(g['methods']['MH'])>f(g['methods']['H']) for g in d['groups'].values())
    p=d['groups']['pucpr']['methods'];ok=[mh['macro_f1']-h['macro_f1']>=.05,wins>=4,f(p['MH'])-f(p['H'])>=-.02,mh['macro_precision']-h['macro_precision']>=-.03,mh['never_recall'] is not None and mh['never_recall']-h['never_recall']>=.05,m['macro_f1']-s['macro_f1']>=.05]
    return dict(methods=out,criteria=ok,n_pass=sum(ok),wins=wins)

