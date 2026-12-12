"""Offline research. Input caches and field outputs never leave this PC."""
from pathlib import Path
import sys,time,json,csv,zipfile,itertools,psutil
import numpy as np
import torch
import cv2 as cv
from background import root,out,views,old
from surface import normals,model,rays,gradients,shift,poisson,fit

base=Path(__file__).resolve().parents[1]
sys.path.extend([str(base),str(base/'study79')])
from geometry79 import ground,unit,deg

def load(p):
    return json.loads(p.read_bytes())

def check(net):
    # Independent pinhole ray intersection with floor, rear wall and two piers.
    K=np.array([[370,0,230],[0,380,98],[0,0,1.]])
    ray=rays(K)
    floor=1/np.maximum(ray[...,1],.001)
    truth=np.minimum(floor,9)
    for x in (-1.3,1.1):
        pole=(abs(4*ray[...,0]-x)<.16)&(ray[...,1]<.25)
        truth[pole]=np.minimum(truth[pole],4)
    n=np.zeros_like(ray)
    n[...,2]=1
    n[truth==floor]=[0,1,0]
    g=gradients(n,K)
    noisy=truth+.6+np.random.default_rng(80).normal(0,.008,truth.shape)
    c,info=shift(noisy,g)
    fixed,_=poisson(noisy+c,g)
    report={'synthetic':{'shift':c,'applied_bias':.6,'fit':info,'depth_mae':[float(abs(z-truth).mean()) for z in (noisy,noisy+c,fixed)]}}
    k=root/'ParkingRealityView80/kitti'
    errors=[]
    with zipfile.ZipFile(k/'data_object_calib.zip') as cal,zipfile.ZipFile(k/'data_object_label_2.zip') as labels:
        for p in sorted((k/'images').glob('*.png')):
            im=cv.imread(str(p))
            P=next(np.array(line.split()[1:],float).reshape(3,4) for line in cal.read(f'training/calib/{p.stem}.txt').decode().splitlines() if line.startswith('P2:'))
            # Held-out object label box vs projection of known cuboid.
            row=next(x.split() for x in labels.read(f'training/label_2/{p.stem}.txt').decode().splitlines()
                if x.startswith('Car ') and float(x.split()[1])<=.05 and x.split()[2]=='0' and float(x.split()[7])-float(x.split()[5])>=48)
            h,w,l,x,y,z,yaw=map(float,row[8:15])
            pts=np.array(list(itertools.product([-l/2,l/2],[-h,0],[-w/2,w/2])))@cv.Rodrigues(np.array([0.,yaw,0.]))[0].T+[x,y,z]
            uv=np.c_[pts,np.ones(8)]@P.T
            uv=uv[:,:2]/uv[:,2:]
            errors.append(float(abs(np.r_[uv.min(0),uv.max(0)]-np.array(row[4:8],float)).mean()))
            intr=np.diag([480/im.shape[1],270/im.shape[0],1])@P[:,:3]
            nn=normals(net,cv.resize(im,(480,270)),intr)
            assert np.isfinite(nn).all()
    report['KITTI']={'images':len(errors),'known_box_edge_mae_px':np.mean(errors),'normal_gt':None}
    return report

def disparity(d):
    return np.median(d)/np.maximum(d,.1*np.median(d))

def consistency(z,n,K,mask):
    xyz=rays(K)*z[...,None]
    normal=unit(np.cross(np.gradient(xyz,axis=1),np.gradient(xyz,axis=0)))
    valid=cv.erode(mask.astype('uint8'),np.ones((3,3),np.uint8))>0
    angles=np.degrees(np.arccos(np.clip(abs((normal*n).sum(-1)),0,1)))
    return float(np.median(angles[valid]))

def dev(net,name,split,cam):
    raw=np.load(root/'ParkingRealityView78/results/dev'/split/name/'observations.npz')
    rec=np.load(old/'dev'/split/name/'reconstruction.npz')
    K=np.array(cam['K'])
    rgb=raw['rgb'][6]
    z=disparity(raw['near_v2'][6])
    mask=rec['semantic_floor']&(raw['vehicle_motion'][6]==0)
    n=normals(net,rgb,K)
    g=gradients(n,K)
    c,info=shift(z,g)
    refined,edges=poisson(z+c,g)
    bg=cv.imread(str(old/'dev'/split/name/'static-background.png'))
    # Per-pixel depth from the same real sample chosen by study 78.
    index=rec['background_source_index'].astype(int)
    back=np.take_along_axis(np.stack([disparity(d) for d in raw['near_v2']]),index.clip(0,11)[None],axis=0)[0]
    same=(cv.absdiff(rgb,bg).sum(-1)<45)&rec['visible']
    matched,params=fit(refined,back,same)
    replace=rec['visible']&((raw['vehicle_motion'][6]>0)|(matched>refined*np.exp(.1)))
    e=np.where(replace,matched,refined)
    full=rec['semantic_floor']&rec['visible']
    # Inverse depth plane in ray coordinates, robust residual reweighting.
    a=rays(K)[full]
    y=1/e[full]
    v=np.linalg.lstsq(a,y,rcond=None)[0]
    for _ in range(4):
        residual=abs(a@v-y)
        weights=np.minimum(1,np.median(residual)*1.5/np.maximum(residual,1e-7))
        v=np.linalg.lstsq(a*weights[:,None],y*weights,rcond=None)[0]
    up=-unit(v)
    fixed=unit(np.array(cam['up'])+up)
    plane=1/np.maximum(rays(K)@v,.01)
    f=np.where(full,plane,e)
    record={'offset':info,'background_affine':params,'replaced_fraction':float(replace.mean()),
            'floor_normal_difference_deg':deg(up,cam['up']),
            'median_normal_disagreement_deg':{key:consistency(depth,n,K,mask) for key,depth in zip('BCDEF',[z,z+c,refined,e,f])}}
    np.savez_compressed(out/f'{name}-{split}.npz',B=z,C=z+c,D=refined,E=e,F=f,n=n,K=K,rgb=rgb,valid=rec['visible'],labels=rec['labels'],edges=edges)
    return record,dict(K=K.tolist(),up=fixed.tolist())

def compare(cams,probes):
    a,b=[ground(probes,c['K'],c['up']) for c in cams]
    err=np.linalg.norm(a-b,axis=1)
    return {'p95_H':float(np.nanquantile(err,.95)),'valid':int(np.isfinite(err).sum()),'total':len(err)}

def registration(a,b,classes=(1,)):
    sift=cv.SIFT_create()
    feat=[]
    for name in [a,b]:
        im=cv.imread(str(out/(name+'-background.png')),0)
        data=np.load(out/(name+'-dev1.npz'))
        mask=np.isin(data['labels'],classes)&data['valid']&(im>0)
        feat.append(sift.detectAndCompute(im,cv.erode(mask.astype(np.uint8)*255,np.ones((9,9),np.uint8))))
    (ka,da),(kb,db)=feat
    if min(len(ka),len(kb))<2:return {'features':[len(ka),len(kb)],'accepted':False}
    def matches(a,b):
        return {(m.queryIdx,m.trainIdx) for m,n in cv.BFMatcher().knnMatch(a,b,k=2) if m.distance<.72*n.distance}
    pairs=sorted(matches(da,db)&{(j,i) for i,j in matches(db,da)})
    result={'features':[len(ka),len(kb)],'mutual':len(pairs),'accepted':False}
    if len(pairs)<12:return result
    x,y=np.float32([(ka[i].pt,kb[j].pt) for i,j in pairs]).transpose(1,0,2)
    test=np.arange(len(x))%3==0
    H,inliers=cv.findHomography(x[~test],y[~test],cv.RANSAC,3)
    if H is not None and inliers.sum()>=8:
        err=np.linalg.norm(cv.perspectiveTransform(x[test,None],H)[:,0]-y[test],axis=1)
        result.update(heldout_p95_px=float(np.quantile(err,.95)),independent_structure_identity=None)
    return result

def run():
    start=time.perf_counter()
    net=model()
    result=check(net)
    print(result,flush=True)
    shared=load(root/'ParkingRealityView80/shared-disjoint/shared.json')['views']
    result['views']={}
    for name in views:
        report={}
        a=[]
        f=[]
        for split in ['dev1','dev2']:
            cam=shared[name]['dev_disjoint_fits'][split]
            rec,fixed=dev(net,name,split,cam)
            report[split]=rec
            a.append(cam)
            f.append(fixed)
        masks=[np.load(old/'validation'/s/name/'reconstruction.npz')['semantic_floor'] for s in ['val1','val2']]
        probes=np.column_stack(np.nonzero(masks[0]&masks[1]))[:,::-1][::7]
        report['A_to_E']=compare(a,probes)
        report['F']=compare(f,probes)
        hits=np.load(out/(name+'-support.npz'))['hits']
        report['observed_fraction']=float((hits>=5).mean())
        report['unknown_fraction']=float((hits<5).mean())
        report['generated_fraction']=0
        report['val_floor_iou']=float((masks[0]&masks[1]).sum()/(masks[0]|masks[1]).sum())
        result['views'][name]=report
        print(name,report['A_to_E'],report['F'],flush=True)
    result['G']={a+'-'+b:registration(a,b) for a,b in itertools.combinations(views,2)}
    result['resources']=dict(seconds=time.perf_counter()-start,peak_cuda_MiB=torch.cuda.max_memory_allocated()/2**20,
        peak_rss_MiB=psutil.Process().memory_info().peak_wset/2**20,weights_bytes=(root/'PRVDSINE/dsine.pt').stat().st_size,
        device=torch.cuda.get_device_name(),torch=torch.__version__)
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    with (out/'metrics.csv').open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['view','stage','p95_H','dev1_normal_proxy_deg','dev2_normal_proxy_deg'])
        for name,r in result['views'].items():
            for stage in 'ABCDEF':
                writer.writerow([name,stage,r['F' if stage=='F' else 'A_to_E']['p95_H'],
                    *[r[s]['median_normal_disagreement_deg'].get(stage) for s in ('dev1','dev2')]])

if __name__=='__main__':
    run()
