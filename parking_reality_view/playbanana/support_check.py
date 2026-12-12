"""Secondary checks for changing ray support and non-floor correspondences."""
from experiment import load,root,out,old,views,ground,registration,itertools,json,np,unit,rays

report={}
for name in views:
    cameras=load(root/'ParkingRealityView80/shared-disjoint/shared.json')['views'][name]['dev_disjoint_fits']
    masks=[np.load(old/'validation'/s/name/'reconstruction.npz')['semantic_floor'] for s in ['val1','val2']]
    probes=np.column_stack(np.nonzero(masks[0]&masks[1]))[:,::-1][::7]
    original=[]
    corrected=[]
    for split in ['dev1','dev2']:
        c=cameras[split]
        d=np.load(out/f'{name}-{split}.npz')
        r=np.load(old/'dev'/split/name/'reconstruction.npz')
        keep=r['semantic_floor']&r['visible']
        v=np.linalg.lstsq(rays(c['K'])[keep],1/d['F'][keep],rcond=None)[0]
        original.append(ground(probes,c['K'],c['up']))
        corrected.append(ground(probes,c['K'],unit(np.array(c['up'])-unit(v))))
    a,b=[np.linalg.norm(p-q,axis=1) for p,q in [original,corrected]]
    valid=np.isfinite(a+b)
    report[name]=dict(common=int(valid.sum()),A=float(np.quantile(a[valid],.95)),F=float(np.quantile(b[valid],.95)),F_all=float(np.nanquantile(b,.95)))
report['wall_column']={a+'-'+b:registration(a,b,(2,3)) for a,b in itertools.combinations(views,2)}
print(report)
(out/'support_check.json').write_text(json.dumps(report,indent=2))
