"""Sensitivity diagnostic only. No modified camera is used for fitting or adoption."""
from core import *
import itertools
results={}
for name in views:
    cams=load(root/'ParkingRealityView80/shared-disjoint/shared.json')['views'][name]['dev_disjoint_fits']
    masks=[np.load(old/'validation'/s/name/'reconstruction.npz')['semantic_floor'] for s in ['val1','val2']]
    uv=np.column_stack(np.nonzero(masks[0]&masks[1]))[:,::-1][::7]
    modes={m:[] for m in ('original','raw','offset','inverse','normal','frozen_F')}
    seg=[]
    for split in ['dev1','dev2']:
        cam=cams[split]
        d=np.load(source/f'{name}-{split}.npz')
        rec=np.load(old/'dev'/split/name/'reconstruction.npz')
        mask=rec['semantic_floor']&d['valid']
        pred,_=variants(d['B'],d['n'],d['K'],mask,np.array(cam['up']))
        modes['original'].append(cam)
        for m in ('raw','offset','inverse','normal'):
            modes[m].append(dict(K=d['K'],up=pred[m][1]))
        u,_=robust_plane(rays(d['K'])[mask],1/d['E'][mask])
        modes['frozen_F'].append(dict(K=d['K'],up=unit(cam['up']+u)))
    stats={}
    for m,(a,b) in modes.items():
        fixed_K=[compare([dict(K=t['K'],up=q['up']) for q in (a,b)],uv)['p95_H'] for t in (a,b)]
        fixed_up=[compare([dict(K=q['K'],up=t['up']) for q in (a,b)],uv)['p95_H'] for t in (a,b)]
        stats[m]=dict(angle_deg=deg(a['up'],b['up']),vary_up=fixed_K,vary_K=fixed_up)
    for phase,splits in [('dev',['dev1','dev2']),('validation',['val1','val2'])]:
        for s in splits:
            votes=np.load(root/'ParkingRealityView78/results'/phase/s/name/'observations.npz')['vehicle_motion']
            seg.append((votes>0).mean(0))
    risk=np.min(seg,axis=0)>.8
    hit=np.load(source/f'{name}-support.npz')['hits']>=5
    d=np.load(source/f'{name}-dev1.npz')
    stats['offline_risk']=dict(supported_pixels=int((risk&hit).sum()),
        mesh_domain=int((risk&hit&d['valid']&(d['labels']>0)).sum()))
    results[name]=stats
    print(name,stats['offline_risk'])
    if name=='bottom_left':print(stats)
save('sensitivity.json',results)
