import numpy as np
def evidence(a,b):
 if not len(a):return [0,0,0,0]
 assert a.shape==b.shape;ok=np.all(np.abs(a-b)<=np.array([25.6,16.]),axis=1);v=b[ok];ids=set((int(x//80),min(5,int(y*6//400))) for x,y in v);left=sum(x<4 for x,y in ids);right=len(ids)-left;assert left+right==len(ids) and len(ids)<=len(v);return [len(v),len(ids),left,right]
def best(v,cut,gap):
 order=np.argsort(-np.asarray(v),kind='stable');i=int(order[0]);return i if v[i]>=cut and v[i]-v[order[1]]>=gap else -1
def choice(c):
 scores=np.max(np.asarray(c),axis=1);assert scores.shape==(3,4);f=int(np.argmax(scores[:,0]));w=best(scores[:,1],5,2);l=best(scores[:,2],2,1);r=best(scores[:,3],2,1);return [f,w,l if l==r else -1]

