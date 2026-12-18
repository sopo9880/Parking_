from collections import Counter
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parents[1]/'reports'/'native-resolution'
def ratio(a,b):return round(100*a/b,4) if b else None
def boot(groups):
    # Paired block resampling, dates/clips remain intact; keep the day/night composition fixed.
    rng=np.random.default_rng(250611);tot=np.zeros((10000,2),np.int64)
    for bs in groups:
        v=np.array([[b['Nsm']-b['Lsm'], b['small']] for b in bs],np.int64)
        ix=rng.integers(0,len(v),(10000,len(v)));tot+=v[ix].sum(1)
    vv=tot[tot[:,1]>0];return ([round(float(t),4) for t in np.percentile(100*vv[:,0]/vv[:,1],[2.5,97.5])] if len(vv) else [None,None]),len(vv)
def summary(data):
    blocks=data['blocks']; ans={}
    for kind,bs in {'dev':blocks['cam1'],'CNR':[b for k,arr in blocks.items() if k.startswith('cam') and k!='cam1' for b in arr],
                    'day':blocks['day'],'night':blocks['night'],'NDIS':blocks['day']+blocks['night']}.items():
        a=Counter()
        for b in bs:a.update(b)
        for z in 'LH':assert a['Nsm']-a[z+'sm']==a['gain'+z]-a['loss'+z]
        table={}
        for k in 'YLNH':
            pc,tp,sm,ed,m75=[a[k+x] for x in ('p','tp','sm','ed','m75')]
            assert 0<=sm<=min(a['small'],tp) and 0<=ed<=min(a['seam'],tp) and 0<=m75<=min(pc,a['gt'])
            table[k]={'pred':pc,'box_tp':tp,'small_tp':sm,'seam_tp':ed,'mask_tp':m75,'box_R':ratio(tp,a['gt']),'small_R':ratio(sm,a['small']),'seam_R':ratio(ed,a['seam']),'mask_F1':ratio(2*m75,pc+a['gt'])}
        ans[kind]={**{k:a[k] for k in ('frames','gt','small','seam','gainL','lossL','gainH','lossH')},'blocks':len(bs),'table':table}
    interval,valid=boot([blocks['day'],blocks['night']]);a=ans['NDIS']; t=a['table']
    def delta(cat,key,base):
        v=ans[cat]['table'];return None if v['N'][key] is None else round(v['N'][key]-v[base][key],4)
    d1=delta('NDIS','small_R','L');d3=delta('NDIS','mask_F1','L');d4=delta('NDIS','mask_F1','H')
    d5=delta('NDIS','seam_R','H'); ds=[delta(g,'small_R','L') for g in ['day','night']]
    tests=[d1 is not None and d1>=5, interval[0] is not None and interval[0]>0,d3>=1,d4>=-1,d5 is not None and d5>=-2,
           None if None in ds else min(ds)>0]
    ans['gates']={'passed':sum(x is True for x in tests),'tests':tests,'delta_pp':[d1,interval,d3,d4,d5,ds],'bootstrap_defined':valid}
    return ans

