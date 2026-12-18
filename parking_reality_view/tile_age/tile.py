"""Offline descriptor-only comparison. Never creates or sends a modified camera frame."""
import hashlib,cv2,numpy as np
def patches(im):
    h,w=im.shape[:2];return [np.ascontiguousarray(im[y:v,x:u]) for y,v in ((0,h//2),(h//2,h)) for x,u in ((0,w//2),(w//2,w))]
def descriptor(p,recode=False):
    if recode:
        ok,j=cv2.imencode('.jpg',p,[cv2.IMWRITE_JPEG_QUALITY,65]);assert ok;p=cv2.imdecode(j,cv2.IMREAD_COLOR)
    a=cv2.resize(cv2.cvtColor(p,cv2.COLOR_BGR2GRAY),(32,24),interpolation=cv2.INTER_AREA).astype(np.int16);return hashlib.sha256(p).digest(),a
def evaluate(a,b,c):
    same=np.array([z[0]==x[0] and z[0]!=y[0] for x,y,z in zip(a,b,c)]);da=np.array([np.abs(z[1]-x[1]).mean() for x,z in zip(a,c)]);db=np.array([np.abs(z[1]-y[1]).mean() for y,z in zip(b,c)]);ratio=(da+.25)/(db+.25)
    def pick(x,mode):
        ii=np.argsort(x,kind='stable');h,t=map(int,ii[:2]);return h if x[h]!=x[t] and db[h]>=1 and (da[h]<=1 if mode=='D' else x[h]<=.5) and (mode!='M' or x[t]-x[h]>=.15) else -1
    out=dict(X=int(np.flatnonzero(same)[0]) if same.sum()==1 else -1,D=pick(da,'D'),R=pick(ratio,'R'),M=pick(ratio,'M'))
    # Independent strict-minimum formulation, including ties and runner-up margin.
    for m,vals in [('D',da),('R',ratio),('M',ratio)]:
        candidates=[j for j in range(4) if db[j]>=1 and (da[j]<=1.0 if m=='D' else vals[j]<=.5) and all(vals[k]>vals[j] and (m!='M' or vals[k]-vals[j]>=.15) for k in range(4) if k!=j)]
        assert out[m]==(candidates[0] if candidates else -1)
    return out
def cases(frames,j):
    x=[[descriptor(p) for p in patches(im)] for im in frames];z=[[descriptor(p,True) for p in patches(im)] for im in frames];arms={}
    for tag in 'UQPJFL':
        f=z if tag in 'QJFL' else x
        ids=[0 if tag=='F' or tag in 'PJ' and k==j else 1 if tag=='L' and k==j else 2 for k in range(4)]
        arms[tag]=evaluate(x[0],x[1],[f[i][k] for k,i in enumerate(ids)])
    return arms

