import base64,zlib
import numpy as np
from itertools import combinations
def unpack(q,shape):
 x,y,w,h,s=q;H,W=shape
 if w==0:
    if q!=[0,0,0,0,'']:raise ValueError('bad empty')
    return np.empty((0,0),np.uint8)
 if not(0<=x<x+w<=W and 0<=y<y+h<=H):raise ValueError('bad bounds')
 raw=zlib.decompress(base64.b64decode(s,validate=True))
 if len(raw)!=(w*h+7)//8:raise ValueError('bad size')
 return np.unpackbits(np.frombuffer(raw,np.uint8),count=w*h).reshape(h,w)
def overlap(q1,v1,q2,v2):
 x,y,w,h=q1[:4];u,v,s,t=q2[:4];l=max(x,u);r=min(x+w,u+s);a=max(y,v);b=min(y+h,v+t)
 if l>=r or a>=b:return 0
 return int(np.count_nonzero(v1[a-y:b-y,l-x:r-x]&v2[a-v:b-v,l-u:r-u]))
def graph(box,items,shape,arm):
 box=np.asarray(box,float).reshape(-1,4);n=len(box);assert len(items)==n
 if arm not in 'FLP':raise ValueError('arm')
 sizes=np.maximum(box[:,2:]-box[:,:2],0).prod(1);wh=np.maximum(0,np.minimum(box[:,None,2:],box[None,:,2:])-np.maximum(box[:,None,:2],box[None,:,:2]));inter=wh.prod(2);den=sizes[:,None]+sizes[None,:]-inter;pair=np.transpose(np.nonzero(np.tril((den>0)&(inter>=.25*den),-1)));use=range(n)if arm=='F'else np.unique(pair)
 masks={};areas={};allocated=0
 for ix in use:
    i=int(ix);it=items[i];x,y,w,h=it[:4];v=unpack(it,shape)
    if arm!='P':
       fill=np.zeros(shape,np.uint8);fill[y:y+h,x:x+w]=v;v=fill
    masks[i]=v;areas[i]=int(np.count_nonzero(v));allocated+=v.nbytes
 g=[]
 for i,j in pair:
    i,j=int(i),int(j);a,b=sorted([areas[i],areas[j]]);v=overlap(items[i],masks[i],items[j],masks[j]) if arm=='P'else int(np.count_nonzero(masks[i]&masks[j]));g.append((i,j,a,b,v,bool(a and 2*a>=b and 10*v>=7*a)))
 return g,allocated
def select(g,order):
 edges={frozenset((i,j))for i,j,a,b,x,ok in g if ok};keep=[];lost=[]
 for i in order:
    p=next((k for k in keep if frozenset((i,k))in edges),None)
    if p is None:keep.append(i)
    else:lost.append([i,p])
 return sorted(keep),lost

