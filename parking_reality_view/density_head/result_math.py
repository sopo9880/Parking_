from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'reports/density-head'
def summary(d):
    groups={'cnr':list('13579'),'pucpr':['pucpr'],'ufpr04':['ufpr04']};groups['cnr']=['cam'+v for v in groups['cnr']]
    out={}
    for g,li in groups.items():
        out[g]={}
        for k in 'HPAM':
            a=[]
            for s in li:
                c=d['cameras'][s];m=c['methods'][k];v={nm:m['sum_'+nm]/m['n_'+nm] if m['n_'+nm] else None for nm in ('cell','frame','empty','occupied','bias')};a.append(v)
            out[g][k]={nm:sum(z[nm] for z in a if z[nm] is not None)/sum(z[nm] is not None for z in a) if any(z[nm] is not None for z in a) else None for nm in a[0]}
    def ratio(g,k1,k2,n):return out[g][k1][n]/out[g][k2][n]
    ok=[ratio('pucpr','M','H','cell')<=.9,ratio('pucpr','M','H','frame')<=.8,ratio('cnr','M','H','cell')<=1.05,ratio('ufpr04','M','H','cell')<=1.05,all(out[g]['M']['cell']<out[g]['P']['cell'] for g in out),all(out[g]['M']['empty']-out[g]['H']['empty']<=.1 for g in out)]
    return dict(groups=out,criteria=ok,n_pass=sum(ok))
