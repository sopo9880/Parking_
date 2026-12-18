from itertools import product,permutations
import numpy as np
from scipy.optimize import linear_sum_assignment
def link(old,new):
 a=np.asarray(old,float).reshape(-1,4);b=np.asarray(new,float).reshape(-1,4)
 if not len(a) or not len(b):return {}
 st=np.maximum(a[:,None,:2],b[:,:2]);en=np.minimum(a[:,None,:2]+a[:,None,2:],b[:,:2]+b[:,2:]);I=np.maximum(0,en-st).prod(2);U=a[:,2:].prod(1)[:,None]+b[:,2:].prod(1)-I;v=I/U;ok=v>=.30;w=np.where(ok,min(v.shape)+1+v,0);i,j=linear_sum_assignment(-w);return {int(jj):int(ii) for ii,jj in zip(i,j) if ok[ii,jj]}
def fragments(ref):
 # input key=(camera, local zero-based frame). Per-camera anonymous local IDs only.
 out={};cnt=0;edges=0
 for c in [1,2,3,4]:
  prev=[];lab=[]
  for j in range(4050):
   now=sorted(ref.get((c,j),[]));m=link(prev,now);new=[];edges+=len(m)
   for i in range(len(now)):
    if i in m:new.append(lab[m[i]])
    else:cnt+=1;new.append(cnt)
   if j%15==0:out[c,j//15]=tuple(new)
   prev,lab=now,new
 return out,cnt,edges
def offers(tri):
 return [v for v in product(tri,repeat=6) if len(set(v))==3]
def score_cyc(tri,per,frags):
 # Precompute six disjoint phase-position bitsets per camera and offset.
 tables={}
 for off in range(per):
  for c in tri:
   for pos in range(6):
    f=[frags.get((c,t),()) for t in range(off+per*pos,270,per*6)]
    tables[off,c,pos]=(sum(1<<i for i in set(k for ids in f for k in ids)),sum(map(len,f)))
 ann={}
 for v in offers(tri):
  a=n=0
  for off in range(per):
   bits=0
   for j,c in enumerate(v):b,m=tables[off,c,j];bits|=b;n+=m
   a+=bits.bit_count()
  ann[v]=(a,n)
 return ann
def choose(tri,values):
 key=lambda cand,h:min(cand,key=lambda p:(-values[p][h],p))
 rot=[s+s for s in permutations(tri)];return {'Q':tuple(tri)*2,'R':key(rot,0),'T':key(values,0),'V':key(values,1)}
