from core import *
import itertools,csv

def line_groups(name):
    pool={k:[] for k in ['floor','vertical','seam']}
    for split in ['val1','val2']:
        folder=old/'validation'/split/name
        image=cv.imread(str(folder/'static-background.png'),0)
        r=np.load(folder/'reconstruction.npz')
        structure=np.isin(r['labels'],[2,3])&r['visible']
        floor=r['semantic_floor']&r['visible']
        both=cv.dilate(structure.astype('uint8'),np.ones((11,11),np.uint8))&cv.dilate(floor.astype('uint8'),np.ones((11,11),np.uint8))
        for x,y,u,v in cv.createLineSegmentDetector().detect(image)[0].reshape(-1,4):
            if np.hypot(u-x,v-y)<25:continue
            pos=np.linspace(y,v,20).astype(int),np.linspace(x,u,20).astype(int)
            if abs(y-v)>=25 and abs(x-u)<=.35*abs(y-v) and structure[pos].mean()>=.7:key='vertical'
            elif both[pos].mean()>=.7:key='seam'
            elif floor[pos].mean()>=.95:key='floor'
            else:continue
            pool[key].append([[x,y],[u,v]])
    return {k:np.array(v,float).reshape(-1,2,2) for k,v in pool.items()}

def families(lines):
    # Group by image direction before seeing any of the candidate cameras.
    if len(lines)<3:return []
    d=lines[:,1]-lines[:,0]
    d=unit(d)
    best=[]
    for axis in d:
        family=lines[np.abs(d@axis)>np.cos(np.radians(15))]
        offsets=family.mean(1)@np.array([-axis[1],axis[0]])
        kept=[]
        for j in offsets.argsort():
            if not kept or offsets[j]-offsets[kept[-1]]>=12:kept.append(j)
        if len(kept)>len(best):best=family[kept]
    return np.asarray(best) if len(best)>=3 else []

def inspect(cam,lines):
    result={}
    for k,L in lines.items():
        if not len(L):continue
        if k=='vertical':
            vp=np.array(cam['K'])@cam['up']
            l=np.cross(np.c_[L[:,0],np.ones(len(L))],vp)
            result['vertical_px']=(abs((l*np.c_[L[:,1],np.ones(len(L))]).sum(1))/np.linalg.norm(l[:,:2],axis=1))
            continue
        p=ground(L.reshape(-1,2),cam['K'],cam['up']).reshape(-1,2,2)
        p=p[np.isfinite(p).all((1,2))]
        if len(p)<3:continue
        d=unit(p[:,1]-p[:,0])
        axis=np.linalg.svd(d,full_matrices=False)[2][0]
        result[k+'_dispersion_deg']=np.median(np.degrees(np.arccos(np.clip(abs(d@axis),0,1))))
        if k=='floor':
            intervals=np.diff(np.sort(p.mean(1)@np.array([-axis[1],axis[0]])))
            result['spacing_cv']=intervals.std()/max(intervals.mean(),1e-8)
    return result

def field(name):
    cams=load(root/'ParkingRealityView80/shared-disjoint/shared.json')['views'][name]['dev_disjoint_fits']
    masks=[np.load(old/'validation'/s/name/'reconstruction.npz')['semantic_floor'] for s in ['val1','val2']]
    probes=np.column_stack(np.nonzero(masks[0]&masks[1]))[:,::-1][::7]
    lines=line_groups(name)
    tracks=load(source/(name+'.json'))['trails']
    seg=[]
    for trail in tracks:
        pts=np.array([p[1:] for p in trail if p[0]>=650])
        if len(pts)>2 and np.linalg.norm(pts[0]-pts[-1])>30:seg.append(pts[[0,-1]])
    lines['aisle']=np.asarray(seg)
    sizes={k:len(L) for k,L in lines.items()}
    for key in ['floor','aisle','seam']:lines[key]=families(lines[key])
    report=dict(raw_lines=sizes,group={k:len(L) for k,L in lines.items()},fits=[],methods={})
    fits={m:[] for m in ['original',*methods,'frozen_F']}
    for split in ['dev1','dev2']:
        d=np.load(source/f'{name}-{split}.npz')
        rec=np.load(old/'dev'/split/name/'reconstruction.npz')
        K=d['K']
        mask=rec['semantic_floor']&d['valid']
        cam=cams[split]
        estimates,stats=variants(d['B'],d['n'],K,mask,np.array(cam['up']))
        fits['original'].append(cam)
        u,_=robust_plane(rays(K)[mask],1/d['E'][mask])
        fits['frozen_F'].append(dict(K=K,up=unit(u+cam['up'])))
        for m,(_,u,_) in estimates.items():fits[m].append(dict(K=K,up=u))
        report['fits'].append(stats)
    for m,pair in fits.items():
        test=[inspect(c,lines) for c in pair]
        report['methods'][m]=dict(**compare(pair,probes),**{k:np.median([t[k] for t in test]) for k in test[0].keys()&test[1].keys()})
    # Visualization only. Spread in projected ground coordinates, not uncertainty calibration.
    d=np.load(source/f'{name}-dev1.npz')
    valid=d['valid']&(d['labels']==1)&(np.load(source/f'{name}-support.npz')['hits']>=5)
    uv=np.column_stack(np.nonzero(valid))[:,::-1]
    proj=np.stack([ground(uv,c['K'],c['up']) for m in methods for c in fits[m]])
    spread=np.sqrt(proj.var(axis=0).sum(1))
    heat=np.full((270,480,3),[34,27,20],np.uint8)
    heat[valid]=cv.applyColorMap(np.uint8(255*np.nan_to_num(spread/.3,nan=0).clip(0,1)),cv.COLORMAP_TURBO).reshape(-1,3)
    heat[uv[~np.isfinite(spread),1],uv[~np.isfinite(spread),0]]=[34,27,20]
    cv.imwrite(str(out/f'{name}-spread.png'),heat)
    return report

if __name__=='__main__':
    results={name:field(name) for name in views}
    save('field.json',results)
    with (out/'field.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames='view method p95_H valid total vertical_px floor_dispersion_deg spacing_cv seam_dispersion_deg aisle_dispersion_deg'.split())
        w.writeheader()
        for name,r in results.items():
            print(name,r['raw_lines'],r['group'])
            for m,row in r['methods'].items():
                print(m,round(row['p95_H'],3))
                w.writerow(dict(view=name,method=m,**row))
