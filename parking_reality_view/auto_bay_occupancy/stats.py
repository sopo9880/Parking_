from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'reports/auto-bay-occupancy'
def ratios(m):
    rr=[]
    for s in (0,1):
        n=sum(m[s]);reported=sum(row[s] for row in m);tp=m[s][s]
        rr.append(dict(n=n,reported=reported,tp=tp,recall=tp/n if n else None,precision=tp/reported if reported else None,f1=2*tp/(n+reported) if (n+reported) else 0))
    return dict(empty=rr[0],occupied=rr[1],joint=sum(z['f1'] for z in rr)/2)
def calc(d):
    mets={};gs=d['groups'];methods=('B','H','M','F','A')
    for k in methods:
        m=[[sum(z['matrix'][k][a][b] for z in gs.values()) for b in range(3)] for a in range(3)]
        rows={g:ratios(z['matrix'][k]) for g,z in gs.items()};r=ratios(m)
        mets[k]=dict(total=m,overall=r,macro=sum(a['joint'] for a in rows.values())/len(rows),by_group={g:a['joint'] for g,a in rows.items()},matched_correct=sum(z['matched_correct'][k] for z in gs.values()))
    h,f=mets['H'],mets['F'];a=h['overall']['empty'];b=f['overall']['empty'];wins=sum(f['by_group'][g]>h['by_group'][g] for g in gs)
    ok=[f['macro']-h['macro']>=.03,wins>=4,b['precision'] is not None and a['precision'] is not None and b['precision']>=a['precision'],a['tp']>0 and b['tp']>=1.10*a['tp'],f['by_group']['pucpr']-h['by_group']['pucpr']>=-.02,d['differences']==0]
    return dict(methods=mets,criteria=ok,n_pass=sum(ok),wins=wins)

