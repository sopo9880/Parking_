from pathlib import Path
from collections import Counter
import numpy as np
OUT=Path(__file__).resolve().parents[1]/'reports/context-halo'
def percent(x,n):return round(100*x/n,4) if n else None
def summary(data):
    b=data['blocks'];groups={'NDIS':b['day']+b['night'],'day':b['day'],'night':b['night'],'CNR':[v for k,bs in b.items() if k.startswith('cam') for v in bs],'UFPR05':b['ufpr05']};ans={}
    for cat,bs in groups.items():
        c=Counter()
        for row in bs:c.update(row)
        tab={};a={k:c[k] for k in ('frames','gt','seam','small','edge_gain','edge_loss')};a['blocks']=len(bs)
        for k in ('HCWN' if cat in ('NDIS','day','night') else 'HCW'):
            p,n,e,s,t=[c[k+z] for z in ('p','box','ed','sm','mask')]
            assert 0<=e<=min(c['seam'],n) and 0<=s<=min(c['small'],n) and 0<=t<=min(c['gt'],p)
            tab[k]=dict(proposals=p,box_tp=n,seam_tp=e,small_tp=s,mask_tp=t,seam_R=percent(e,c['seam']),nonseam_R=percent(n-e,c['gt']-c['seam']),small_R=percent(s,c['small']),mask_F1=percent(2*t,p+c['gt']))
        assert c['Wed']-c['Ced']==a['edge_gain']-a['edge_loss'];a['table']=tab;ans[cat]=a
    rng=np.random.default_rng(661203);z=np.zeros((10000,2),np.int64)
    for bs in (b['day'],b['night']):
        v=np.array([[a['Wed']-a['Ced'],a['seam']] for a in bs],int);ix=rng.integers(0,len(v),(10000,len(v)));z+=v[ix].sum(1)
    good=z[z[:,1]>0];ci=[round(float(v),4) for v in np.percentile(100*good[:,0]/good[:,1],[2.5,97.5])]
    def diff(g,b,kind='seam_R'):
        t=ans[g]['table'];return None if t['W'][kind] is None else round(t['W'][kind]-t[b][kind],4)
    delta=[diff('NDIS','C'),ci,diff('NDIS','N'),diff('NDIS','H'),diff('NDIS','N','small_R'),[diff(g,'C') for g in ('CNR','UFPR05')]]
    ok=[delta[0]>=3,ci[0]>0,delta[2]>=4,delta[3]>=-2,delta[4]>=-5,min(delta[5])>0]
    ans['gates']=dict(delta_pp=delta,tests=ok,passed=sum(ok),valid_bootstrap=len(good));return ans

