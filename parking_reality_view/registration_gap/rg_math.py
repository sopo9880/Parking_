import cv2,numpy as np,math,itertools
GRID=np.asarray([(x,y) for x,y in itertools.product((128,320,512),(80,200,320))],float);SIZE=np.array([640.,400.]);DELTA=np.array([51.,8.])
def mutual(f,g,orb):
 a,da=f;b,db=g
 if da is None or db is None or len(da)<2 or len(db)<2:return a[:0],b[:0]
 bf=cv2.BFMatcher(cv2.NORM_HAMMING if orb else cv2.NORM_L2);u={(m.queryIdx,m.trainIdx) for m,n in bf.knnMatch(da,db,k=2) if m.distance<.77*n.distance};v={(m.trainIdx,m.queryIdx) for m,n in bf.knnMatch(db,da,k=2) if m.distance<.77*n.distance};p=sorted(u&v)
 if not p:return a[:0],b[:0]
 i,j=np.asarray(p).T;return a[i],b[j]
def support(a,b):
 def here(v):
    p={(int(x//80),min(5,int(y*6//400))) for x,y in v};k=sum(x<4 for x,y in p);return min(k,len(p)-k)
 return min(here(a),here(b))>=2
def direct(a,b):
 ok=np.all(np.abs(a-b)<=.04*SIZE,axis=1);return bool(support(a[ok],b[ok]))
def infer(a,b):
 norm=np.linalg.norm(b-a,axis=1);ok=norm<=3;i=bool(ok.sum()>=10 and support(a[ok],b[ok]));A=False;large=False;shift=None
 if len(a)>=10:
    cv2.setRNGSeed(38107);m,inl=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=2000,confidence=.995,refineIters=10)
    if m is not None and np.isfinite(m).all():
        d=GRID@m[:,:2].T+m[:,2]-GRID;ok=np.linalg.norm(a@m[:,:2].T+m[:,2]-b,axis=1)<=3;span=np.median(np.linalg.norm(d,axis=1));rot=abs(math.degrees(math.atan2(m[1,0],m[0,0])));scale=np.linalg.norm(m[:,0]);A=bool(.75<=scale<=1.3 and rot<=15 and span<=.25*np.linalg.norm(SIZE) and ok.sum()>=10 and support(a[ok],b[ok]));large=A and int(np.any(np.abs(d)>.04*SIZE,axis=1).sum())>=5
        if A:shift=d
 return i,A,large,shift
def cmp(f,g,synthetic=False):
 a,b=mutual(f[0],g[0],True);o=direct(a,b);a,b=mutual(f[1],g[1],False);s=direct(a,b);i,A,l,v=infer(a,b);err=None if not synthetic or v is None else float(np.median(np.linalg.norm(v-DELTA,axis=1)));return [o,s,i,A,l,err]

