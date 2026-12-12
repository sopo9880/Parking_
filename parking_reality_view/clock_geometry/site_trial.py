"""Local camera-pair fits. Store selection before reading any held-out coordinates."""
from time import perf_counter
import json
import sys
import psutil
import numpy as np
import cv2 as cv
from base import CACHE,CAMS,PAIRS,dump,OUT,sha,HOME,read
from align import train,xy,payload,valid,inside,project,one_to_one,EMPTY,grid
from validation import temporal,correct,consistency

REFERENCE='df84022e7703be7794b47c08ab5c9c46444d2e2c1909081b5786beb0d4d4a9f0'


def contact(a,b):
    """Frozen reciprocal same-class movement rule, but report the bottom, not center."""
    if not len(a) or not len(b):return EMPTY
    a,b=np.array(a),np.array(b)
    ca,cb=(a[:,:2]+a[:,2:4])/2,(b[:,:2]+b[:,2:4])/2
    dist=np.linalg.norm(ca[:,None]-cb,axis=2)
    dist[a[:,None,5]!=b[None,:,5]]=np.inf
    nearest=dist.argmin(0)
    idx=np.arange(len(b))
    length=dist[nearest,idx]
    width=b[:,2]-b[:,0]
    ok=(dist.argmin(1)[nearest]==idx)&(length>=.1*width)&(length<=width)&(width>0)&(b[:,3]<485)
    return np.c_[cb[ok,0],b[ok,3]]/864


def field(phase,fps):
    file=CACHE/'detections.jsonl'
    if sha(file)!=REFERENCE:raise ValueError('Unexpected detector cache')
    lo,hi=(0,590) if phase=='fit' else (650,1230)
    seq=[[] for _ in CAMS]
    frames={}
    with file.open(encoding="utf8") as f:
        for line in f:
            # Stop immediately after the last required prefix observation.
            t,view=json.loads(line)
            if t<lo*10 or t%(10//fps):continue
            if t>=hi*10:break
            frames[t]=view
            for j in range(3):
                seq[j].append(contact(frames[t-10][j],view[j]) if t-10 in frames else EMPTY)
    assert len(seq[0])==(hi-lo)*fps
    return seq


def restore(name):
    d=read(name)
    for r in d['fits'].values():
        for k in ['H','H0']:
            if r[k] is not None:r[k]=np.array(r[k])
        r['supports']=[np.array(p).reshape(-1,2) for p in r['supports']]
    return d


def fit_site():
    start=perf_counter()
    sealed={}
    for fps in (2,5):
        clips=field('fit',fps)
        learned={}
        for a,b in PAIRS:
            key=CAMS[a]+'__'+CAMS[b]
            t=perf_counter()
            model=train(clips[a],clips[b],fps,range(-2*fps,2*fps+1))
            learned[key]=model
            print(fps,key,'development only',round(perf_counter()-t,3),model['lag_s'],model['checks'],flush=True)
        path=f'geometry-{fps}-local.json'
        dump(path,dict(fps=fps,fits=learned))
        sealed[path]=sha(OUT/path)
    dump('seal.json',dict(weights=REFERENCE,outputs=sealed,duration_s=perf_counter()-start))


def line_distance(a,b):
    # Symmetric nearest-line check. Endpoints need not coincide on a fragment.
    x=a[:,1]-a[:,0];y=b[:,1]-b[:,0]
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-10)
    y=y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1.e-10)
    d=np.abs(x@y.T)
    def test(u,v,axis):
        delta=u[:,None,:,:]-v[None,:,None,0,:]
        along=(delta*axis[None,:,None,:]).sum(3)
        across=np.abs((delta*axis[None,:,None,::-1]*[-1,1]).sum(3)).max(2)
        length=np.linalg.norm(v[:,1]-v[:,0],axis=1)
        common=np.minimum(along.max(2),length)-np.maximum(along.min(2),0)
        fraction=common/np.maximum(1.e-8,np.minimum(length,np.ptp(along,axis=2)))
        return across,fraction
    e,f=test(a,b,y);g,k=test(b,a,x)
    error=np.maximum(e,g.T)
    valid=(error<=5)&(np.minimum(f,k.T)>=.5)&(d>=np.cos(np.deg2rad(10)))
    return np.where(valid,min(len(a),len(b))+1-error/6,0.)


def lines(camera):
    """Study 78 automatic floor mask in two future windows. Never used to fit H."""
    data=HOME/'ParkingRealityView78'/'analysis'/'validation'
    subsets=[]
    for part in ('val1','val2'):
        d=data/part/camera
        with np.load(d/'reconstruction.npz') as rec:
            floor=rec['visible'].astype(bool)&rec['semantic_floor'].astype(bool)
        img=cv.imread(str(d/'static-background.png'),0)
        if img.shape!=(270,480):raise ValueError('Background dimensions')
        raw=cv.createLineSegmentDetector().detect(img)[0]
        fragments=[]
        if raw is not None:
            for l in raw.reshape(-1,2,2):
                if np.linalg.norm(l[1]-l[0])<25:continue
                x,y=np.linspace(l[0],l[1],20).astype(int).T
                if floor[y,x].mean()>=.95:fragments.append(l)
        subsets.append(np.asarray(fragments,float).reshape(-1,2,2))
    a,b=subsets
    i,j=one_to_one(line_distance(a,b))
    # Avoid counting multiple line fragments twice.
    stable=[]
    for seg in sorted(a[i],key=lambda v:-np.linalg.norm(v[0]-v[1])):
        if not stable or not line_distance(seg[None],np.stack(stable)).any():stable.append(seg)
    return np.array(stable).reshape(-1,2,2),dict(val1=len(a),val2=len(b),repeat=len(i),distinct=len(stable))


def varied(lines):
    if len(lines)<3:return False
    d=lines[:,1]-lines[:,0]
    d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1.e-12)
    return bool((abs(d@d.T)<=np.cos(np.deg2rad(15))).any())


def structures(a,b,model):
    H=model['H']
    if not valid(H):return dict(evaluated=False,pass_lines=False,reason='no_mapping')
    u,v=model['supports']
    def supported(p,h):
        return p[inside(h,p.reshape(-1,2)/480).reshape(-1,2).all(1)]
    a=supported(a,u);b=supported(b,v)
    if not len(a) or not len(b):
        return dict(evaluated=False,pass_lines=False,inside=[len(a),len(b)],reason='no_supported_line_pair')
    def convert(p,M):
        return project(p.reshape(-1,2)/480,M).reshape(-1,2,2)*480
    fwd=line_distance(convert(a,H),b)
    rev=line_distance(convert(b,np.linalg.inv(H)),a)
    i,j=one_to_one(np.minimum(fwd,rev.T))
    return dict(evaluated=True,matched=len(i),inside=[len(a),len(b)],
                pass_lines=varied(a[i]) and varied(b[j]))


def evaluate_site():
    start=perf_counter()
    seal=read('seal.json')
    for name,h in seal['outputs'].items():assert sha(OUT/name)==h
    maps={str(fps):restore(f'geometry-{fps}-local.json')['fits'] for fps in (2,5)}
    obs=[lines(c) for c in CAMS]
    fits={}
    for fps in (2,5):
        sec=field('test',fps)
        records={}
        for a,b in PAIRS:
            key=CAMS[a]+'__'+CAMS[b]
            fit=maps[str(fps)][key]
            matched=temporal(sec[a],sec[b],fps,fit)
            # Same geometry at lag zero isolates the effect of a pure time change.
            baseline=temporal(sec[a],sec[b],fps,fit,0)
            l=structures(obs[a][0],obs[b][0],fit)
            records[key]=dict(train=payload(fit),movement=matched,fixed_clock=baseline,structure=l,
                              all_contacts=[sum(map(len,sec[i])) for i in (a,b)])
        correct([r['movement'] for r in records.values()])
        fits[str(fps)]=records
    final={}
    for key in fits['2']:
        cross=consistency(maps['2'][key],maps['5'][key])
        ok=dict(stable=cross['usable'])
        for fps in ('2','5'):
            r=fits[fps][key]
            ok['development_'+fps]=r['train']['ok']
            ok['motion_'+fps]=r['movement']['pass_time']
            ok['structure_'+fps]=r['structure']['pass_lines']
            print(fps,key,'holdout',r['movement']['matched_frames'],r['movement']['holm'],r['structure'],flush=True)
        final[key]=dict(stability=cross,criteria=ok,qualified=all(ok.values()))
    dump('geometry.json',dict(seal=seal,lines={k:s for k,(_,s) in zip(CAMS,obs)},
         frequencies=fits,connections=final,vehicle_id_accuracy=None,physical_error_m=None,
         duration_s=perf_counter()-start,peak_working_set_mib=psutil.Process().memory_info().peak_wset/2**20))


if __name__=='__main__':
    for mode in sys.argv[1:]:
        {'train':fit_site,'test':evaluate_site}[mode]()
