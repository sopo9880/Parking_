import cv2,numpy as np
def tracked(a,b):
 p=cv2.goodFeaturesToTrack(a,1500,.01,3,blockSize=5)
 if p is None:return np.zeros((0,2)),np.zeros((0,2))
 kw=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01));q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,**kw);rr,ok2,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**kw);p=p.reshape(-1,2).astype(float);q=q.reshape(-1,2).astype(float);rr=rr.reshape(-1,2);good=(ok.ravel()>0)&(ok2.ravel()>0)&(np.linalg.norm(p-rr,axis=1)<=1.5)&(np.linalg.norm(p-q,axis=1)<=60)
 return p[good],q[good]-p[good]
def step(x,features,motion):
 v=motion[np.linalg.norm(features-x,axis=1)<=25]
 if len(v)<3:return None
 md=np.median(v,axis=0);subset=v[np.linalg.norm(v-md,axis=1)<=3]
 if len(subset)<3 or len(subset)*2<len(v):return None
 return tuple(np.rint(x+np.median(subset,axis=0)).astype(int))
def vet(items,raw,ground):
 out=[];h,w=ground.shape
 for x,y in items:
  x=int(x);y=int(y)
  if x<3 or x+3>=w or y<0 or y+6>=h or ground[y+1:y+7,x-3:x+4].sum()<21:continue
  if any((u-x)**2+(v-y)**2<=36 for u,v in list(raw)+out):continue
  out.append([x,y])
 return out
def propose(start,raw,ground,features,motion):
 a=[];z=[]
 for p in start:
  v=step(np.asarray(p),features,motion)
  if v is not None:a.append(v);z.append(p)
 return {k:vet(v,raw,ground) for k,v in [('F',a),('Z',z),('P',start)]}

