"""Find periodic display evidence without reading text, visual inspection, or manual ROIs."""
from time import perf_counter
import cv2 as cv
import numpy as np

from base import CAMS,OUT,dump,read,sha,pts,frames,grids

HALF=5
SIDE=2*HALF+1
K=4


def features(img):
    pix=img.astype(np.float32)
    return pix-cv.blur(pix,(9,9))


def peaks(video):
    """Rank local 11x11 patches with emphasis on a repeating 10 s digit over 9/11 s lags."""
    x=np.empty(video.shape,np.float32)
    for j,frame in enumerate(video):
        x[j]=features(frame)
    x-=x.mean(0)
    base=x[110:]
    def cov(a,b):
        return cv.blur(np.einsum('ijk,ijk->jk',a,b)/len(a),(SIDE,SIDE))
    scores=[]
    power=cov(base,base)
    for shift in [90,100,110]:
        y=x[110-shift:-shift]
        scores.append(cov(base,y)/np.maximum(np.sqrt(power*cov(y,y)),1e-4))
    score=(scores[1]-(scores[0]+scores[2])*.5)*power/(power+1)
    v=HALF+4
    score[:v]=score[-v:]=-np.inf
    score[:,:v]=score[:,-v:]=-np.inf
    crops=[]
    for _ in range(K):
        y0,x0=np.unravel_index(np.argmax(score),score.shape)
        crops.append((int(x0),int(y0)))
        score[max(0,y0-SIDE):y0+SIDE+1,max(0,x0-SIDE):x0+SIDE+1]=-np.inf
    return crops


def stats(x,stamp,rate):
    flat=x.reshape(len(x),-1).astype(np.float64)
    flat-=flat.mean(0)
    def corr(sec):
        a,b=flat[sec*rate:],flat[:-sec*rate]
        if not len(a):return None
        dot=lambda p,q:np.einsum('ij,ij->',p,q)
        return float(dot(a,b)/np.sqrt(max(dot(a,a)*dot(b,b),1.e-12)))
    r={str(t):corr(t) for t in (1,9,10,11,59,60,61)}
    energy=np.sqrt((np.diff(flat,axis=0)**2).mean(1))
    # Noise floor determined inside a camera independent of any other view.
    w=np.maximum(0,energy-np.median(energy))**2
    w=np.minimum(w,np.quantile(w,.995))
    tm=(stamp[1:]+stamp[:-1])/2
    c=np.sum(w*np.exp(2j*np.pi*tm))/max(w.sum(),1.e-9)
    excess=r['10']-(r['9']+r['11'])/2
    phase=np.angle(c)/2/np.pi
    return dict(n=len(stamp),correlation=r,over_neighbors=excess,
                phase_concentration=float(abs(c)),phase_s=phase,
                cyclic=bool(excess>=.25 and abs(c)>=.5))


def discover():
    t=perf_counter()
    path=OUT/'prefix-local.npy'
    assert sha(path)==read('prefix-local.json')['prefix_sha']
    v=np.load(path,mmap_mode='r')
    times=pts()[::3][:v.shape[1]]
    result={}
    for name,seq in zip(CAMS,v):
        best=peaks(seq)
        records=[]
        for x,y in best:
            crop=seq[:,y-HALF-4:y+HALF+5,x-HALF-4:x+HALF+5]
            measurements=stats(np.array([features(a)[4:-4,4:-4] for a in crop]),times,10)
            records.append(dict(center=[x,y],prefix=measurements))
            print(name,x,y,round(measurements['over_neighbors'],3),
                  round(measurements['phase_concentration'],3),round(measurements['phase_s'],3))
        result[name]=records
    dump('clock-rois-local.json',dict(views=result,runtime_s=perf_counter()-t))
    print('time',round(perf_counter()-t,3))


def regions():
    plan=read('clock-rois-local.json')['views']
    lattice=[]
    radius=HALF+4
    yy,xx=np.mgrid[-radius:radius+1,-radius:radius+1]
    for name,matrix in zip(CAMS,grids()):
        for item in plan[name]:
            x,y=item['center']
            lattice.append(cv.perspectiveTransform(np.dstack([xx+x,yy+y]).astype(np.float32),np.linalg.inv(matrix)))
    return cv.convertMaps(np.vstack(lattice),None,cv.CV_16SC2)


def extract():
    start=perf_counter()
    stamp=pts()
    from refresh import Recorder
    recorder=Recorder(len(stamp))
    a,b=regions()
    count=len(CAMS)*K
    length=SIDE+8
    data=np.empty([len(stamp),count,SIDE,SIDE],np.float32)
    for i,im in frames():
        recorder.add(i,im)
        small=features(cv.remap(im,a,b,cv.INTER_LINEAR))
        data[i]=small.reshape(count,length,length)[:,4:-4,4:-4]
        if i%6000==0:print('native observations',i,'/',len(stamp),round(perf_counter()-start,1),flush=True)
    if i!=len(stamp)-1:raise ValueError('Decoded timestamps do not match')
    path=OUT/'clock-patches-local.npy'
    np.save(path,data)
    recorder.save()
    dump('clock-extract-local.json',dict(n=len(data),elapsed=perf_counter()-start,
        roi_hash=sha(OUT/'clock-rois-local.json'),patches_hash=sha(path)))


def validate():
    info=read('clock-extract-local.json')
    assert info['roi_hash']==sha(OUT/'clock-rois-local.json')
    path=OUT/'clock-patches-local.npy'
    assert info['patches_hash']==sha(path)
    data=np.load(path,mmap_mode='r')
    stamp=pts()
    results={}
    for j,camera in enumerate(CAMS):
        out=[]
        for k,item in enumerate(read('clock-rois-local.json')['views'][camera]):
            feature=data[:,K*j+k]
            rec=dict(prefix=item['prefix'])
            for group,t0,t1 in [('development',180,590),('reserved',650,1230)]:
                sel=(stamp>=t0)&(stamp<t1)
                rec[group]=stats(feature[sel],stamp[sel],30)
            rec['replicated']=bool(rec['development']['cyclic'] and rec['reserved']['cyclic'])
            out.append(rec)
        results[camera]=out
        print(camera,[(round(r['development']['over_neighbors'],3),round(r['development']['phase_concentration'],3),
                       round(r['reserved']['over_neighbors'],3),round(r['reserved']['phase_concentration'],3),
                       r['replicated']) for r in out])
    timeline=dict(frames=len(stamp),duration_s=stamp[-1],
                  interval_ms=np.quantile(np.diff(stamp),[0,.5,1])*1000,
                  count_grid_drift_ms=(stamp[-1]-(len(stamp)-1)/30)*1000)
    dump('clock.json',dict(timeline=timeline,views=results,capture_offset_s=None,clock_identity=None,
            timing_s=dict(search=read('clock-rois-local.json')['runtime_s'],prefix=read('prefix-local.json')['seconds'],
                          native=info['elapsed'])))


if __name__=='__main__':
    import sys
    tasks=dict(discover=discover,extract=extract,validate=validate)
    for stage in sys.argv[1:]:tasks[stage]()
