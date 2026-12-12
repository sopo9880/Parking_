"""Check camera changes against unused structural lines and uncorrected depth."""
from experiment import load,root,out,old,views,unit,rays,compare,cv,np,json

def tilt(camera,z,mask):
    X=rays(camera['K'])[mask]
    y=1/z[mask]
    fit=np.linalg.lstsq(X,y,rcond=None)[0]
    for _ in range(4):
        err=abs(X@fit-y)
        w=np.minimum(1,1.5*np.median(err)/np.maximum(err,1e-7))
        fit=np.linalg.lstsq(X*w[:,None],y*w,rcond=None)[0]
    return dict(K=camera['K'],up=unit(np.array(camera['up'])-unit(fit)).tolist())

def structures(name):
    lines=[]
    for split in ['val1','val2']:
        folder=old/'validation'/split/name
        im=cv.imread(str(folder/'static-background.png'),0)
        r=np.load(folder/'reconstruction.npz')
        structure=np.isin(r['labels'],[2,3])&r['visible']
        for x,y,u,v in cv.createLineSegmentDetector().detect(im)[0].reshape(-1,4):
            if abs(y-v)<25 or abs(x-u)>.35*abs(y-v):
                continue
            if structure[np.linspace(y,v,20).astype(int).clip(0,269),np.linspace(x,u,20).astype(int).clip(0,479)].mean()>=.7:
                lines.append(([x,y,1.],[u,v,1.]))
    return lines

def vertical(cameras,lines):
    errors=[]
    for cam in cameras:
        vp=np.array(cam['K'])@cam['up']
        for p,q in lines:
            line=np.cross(p,vp)
            errors.append(abs(line@q)/np.linalg.norm(line[:2]))
    return float(np.median(errors)) if errors else None

results={}
tracks=load(root/'ParkingMovingCount/aisle/2fps_causal.json')['tracks']
for name in views:
    cameras=list(load(root/'ParkingRealityView80/shared-disjoint/shared.json')['views'][name]['dev_disjoint_fits'].values())
    masks=[np.load(old/'validation'/s/name/'reconstruction.npz')['semantic_floor'] for s in ['val1','val2']]
    probes=np.column_stack(np.nonzero(masks[0]&masks[1]))[:,::-1][::7]
    lines=structures(name)
    stats={'line_candidates':len(lines),'A_vertical_px':vertical(cameras,lines)}
    for stage in 'BCDE':
        fitted=[]
        for i,split in enumerate(['dev1','dev2']):
            d=np.load(out/f'{name}-{split}.npz')
            mask=(d['labels']==1)&d['valid']
            fitted.append(tilt(cameras[i],d[stage],mask))
        stats[stage+'+plane']=dict(**compare(fitted,probes),vertical_px=vertical(fitted,lines))
    results[name]=stats
    d=np.load(out/f'{name}-dev1.npz')
    support=np.load(out/f'{name}-support.npz')['hits']>=5
    bg=cv.imread(str(out/(name+'-background.png')))
    n=d['n']
    cv.imwrite(str(out/f'{name}-normal.png'),np.uint8(np.clip((n[:,:,::-1]+1)*127.5,0,255)))
    cv.imwrite(str(out/f'{name}-before.png'),d['rgb'])
    labels=d['labels']
    valid=d['valid']&support&(labels>0)
    stats['model_support_fraction']=float(valid.mean())
    stats['structure_pixels']={s:int(((labels==i)&valid).sum()) for i,s in enumerate(['unknown','floor','wall','column','ceiling'])}
    lane=np.zeros_like(labels)
    trails=[]
    for row in tracks[name]:
        trail=[[t,round((b[0]+b[2])/3.6,1),round(b[3]/1.8,1)] for t,b in row['path']]
        trails.append(trail)
        for a,b in zip(trail,trail[1:]):
            if b[0]-a[0]<=1:
                cv.line(lane,tuple(np.int32(a[1:])),tuple(np.int32(b[1:])),255,9)
    cv.imwrite(str(out/f'{name}-aisle.png'),lane)
    lines_img=np.zeros_like(labels)
    for x,y,u,v in cv.createLineSegmentDetector().detect(cv.cvtColor(bg,cv.COLOR_BGR2GRAY))[0].reshape(-1,4):
        if np.hypot(x-u,y-v)>25 and (labels[np.linspace(y,v,12).astype(int).clip(0,269),np.linspace(x,u,12).astype(int).clip(0,479)]==1).all():
            cv.line(lines_img,(int(x),int(y)),(int(u),int(v)),255,1)
    cv.imwrite(str(out/f'{name}-lines.png'),lines_img)
    colors=np.array([[30,32,40],[75,163,142],[102,133,199],[240,169,60],[154,162,178]],np.uint8)
    segmentation=colors[labels]
    segmentation[~valid]=colors[0]
    segmentation[(lane>0)&valid]=[210,124,68]
    segmentation[(lines_img>0)&valid]=255
    cv.imwrite(str(out/f'{name}-structure.png'),segmentation[:,:,::-1])
    # Grid projection only in observed, semantically supported cells.
    grid=np.full(labels.shape,-1,int)
    y,x=np.nonzero(valid[::4,::4])
    y,x=y*4,x*4
    grid[y,x]=np.arange(len(y))
    faces=[]
    edge_map=d['edges']
    fitted_depth=d['F']
    for a,b in zip(y,x):
        block=grid[a:a+5:4,b:b+5:4]
        if block.size!=4 or block.min()<0:continue
        area=np.s_[a:a+5,b:b+5]
        if not valid[area].all() or np.ptp(labels[area]) or np.ptp(np.log(fitted_depth[area]))>.12:continue
        if not edge_map[0,a:a+5,b:b+4].all() or not edge_map[1,a:a+4,b:b+5].all():continue
        i,j,k,l=block.ravel()
        faces.extend([[int(i),int(j),int(l)],[int(i),int(l),int(k)]])
    vertices={}
    for key in ['B','F']:
        z=d[key]
        cv.imwrite(str(out/f'{name}-{key}.png'),cv.applyColorMap(np.uint8(255*np.clip(z/3,0,1)),cv.COLORMAP_TURBO))
        points=rays(d['K'])[y,x]*z[y,x,None]
        vertices[key]=points.round(5).tolist()
        with (out/f'{name}-{key}.obj').open('w') as file:
            file.write('# Relative camera space. Inferred geometry. No physical scale.\n')
            np.savetxt(file,points,fmt='v %.6f %.6f %.6f')
            if key=='F' and faces:np.savetxt(file,np.array(faces)+1,fmt='f %d %d %d')
    points=vertices['F']
    with (out/f'{name}.ply').open('w') as file:
        file.write(f'ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n')
        np.savetxt(file,points,fmt='%.6f')
    data=dict(**vertices,faces=faces,color=bg[y,x,::-1].tolist(),kind=segmentation[y,x].tolist(),
        frustum=rays(d['K'])[[0,0,269,269],[0,479,479,0]].tolist(),trails=trails)
    target=out/f'{name}.json'
    target.write_text(json.dumps(data,separators=(',',':')))
    stats.update(points=len(points),triangles=len(faces),scene_bytes=target.stat().st_size)
print(json.dumps(results,indent=2))
(out/'diagnostics.json').write_text(json.dumps(results,indent=2))
