from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'reports/zoom-witness-cap'
def summary(z):
    parts={'cnr':['cam'+v for v in '13579'],**{g:[g] for g in ('pucpr','ufpr04','day','night')}};res={}
    for g,li in parts.items():
        r={}
        for k in 'HMRBLU':
            r[k]={}
            for n in ('cell','empty','frame','bias'):
                arr=[z['cameras'][c]['m'][k] for c in li];v=[a['sum_'+n]/a['n_'+n] for a in arr if a['n_'+n]]
                r[k][n]=sum(v)/len(v) if v else None
        res[g]=r
    def diff(g,base,n):return res[g]['L'][n]-res[g][base][n]
    ok=[res['pucpr']['L']['cell']<=res['pucpr']['H']['cell']*.9,res['pucpr']['L']['frame']<=res['pucpr']['H']['frame']*.9,all(diff(g,'H','cell')<=.02 for g in ('cnr','ufpr04')),all(diff(g,'H','cell')<=.02 for g in ('day','night')),diff('pucpr','B','cell')<0 and all(diff(g,'B','cell')<=.02 for g in res if g!='pucpr'),all(diff(g,'H','empty')<=.02 for g in res)]
    return dict(groups=res,criteria=ok,n_pass=sum(ok))
