import json
from collections import Counter
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[1]/'reports'/'frame-budget'
def vals(c):
    den=c['gt']+c['pred']
    return dict(f75=200*c['tp75']/den,f50=200*c['tp50']/den,mask_iou=100*c['iq']/(1e6*c['nonempty']),smallR=100*c['smallTP']/max(1,c['small']),bytes=c['bytes'],gt=c['gt'],tp=c['tp75'],pred=c['pred'],n=c['nonempty'],images=c['images'],lostU=c['lostVsU'],gainedU=c['gainedVsU'],small=c['small'],smallTP=c['smallTP'],lv=[c['level8'],c['level16'],c['level20']])
def run():
    raw=json.loads((D/'held.json').read_text('utf8'));dev=json.loads((D/'dev.json').read_text('utf8'));g=raw['groups']
    sets={'ndis':sorted(z for z in g if z.startswith('NDIS')),'cnr':sorted(z for z in g if z.startswith('cam')),'day':['NDIS_day'],'night':['NDIS_night']}
    tabs={label:{t:vals(sum((Counter(g[z][t]) for z in zs),Counter())) for t in g[zs[0]]} for label,zs in sets.items()}
    a=tabs['ndis'];k,u=a['K'],a['U'];gates=[True,k['mask_iou']-u['mask_iou']>=.2,k['f75']-u['f75']>=1,all(tabs[z]['K']['f75']-tabs[z]['F']['f75']>=-1 for z in ('day','night')),tabs['cnr']['K']['f75']-tabs['cnr']['U']['f75']>=-.5]
    blocks={g:len(d) for g,d in raw['blocks'].items()}
    ci={};rng=np.random.default_rng(721)
    for label in ('day','night'):
        b=raw['blocks'][sets[label][0]]
        if len(b)<3:ci[label]=None;continue
        v=np.array([[x['K']['tp75']-x['U']['tp75'],x['K']['gt']+x['K']['pred']] for x in b],dtype=float)
        a_=v[rng.integers(0,len(b),(10000,len(b)))].sum(1);ci[label]=np.quantile(200*a_[:,0]/a_[:,1],[.025,.975]).tolist()
    result=dict(tables=tabs,dev={t:vals(c) for t,c in dev['groups']['cam1'].items()},gates=gates,blocks=blocks,delta_ci=ci,missing=raw['skipped'])
    (D/'summary.json').write_text(json.dumps(result,sort_keys=True,indent=1)+'\n','utf8')
    print('gates',gates,'blocks',blocks,'CI',ci,'missing',raw['skipped'])
    for l,a in tabs.items():
        print(l,[(t,round(v['f75'],4),round(v['mask_iou'],4),v['tp'],v['gt'],v['pred'],v['images'],v['gainedU'],v['lostU']) for t,v in a.items()])
if __name__=='__main__':run()
