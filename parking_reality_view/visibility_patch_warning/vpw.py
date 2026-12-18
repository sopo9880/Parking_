import numpy as np
from collections import deque
H,W=12,16
def patches(im):
 a=np.asarray(im,dtype=float)
 if a.shape!=(96,128):raise ValueError('128 x 96 thumbnail required')
 a=a.reshape(H,8,W,8).transpose(0,2,1,3).reshape(H,W,64);c=a-a.mean(axis=-1,keepdims=True);sd=np.sqrt(np.mean(c*c,axis=-1));return c,sd
def scores(refs,im):
 x,sd=patches(im);v,s=refs;dot=(v*x).mean(axis=-1);den=s*sd[None];corr=np.divide(dot,den,out=np.zeros_like(dot),where=den>1e-12);have=(s>=2)&(sd[None]>=2);both=(s<2)&(sd[None]<2);corr=np.where(have,np.clip(corr,-1,1),both.astype(float));f=1-corr.max(0);l=np.maximum(0,np.log((np.median(s,axis=0)+2)/(sd+2)));return dict(F=f,L=l)
def prep(ims):
    z=[patches(im)for im in ims];return np.stack([u for u,_ in z]),np.stack([s for _,s in z])
def connected(mask):
 m=np.array(mask,bool);seen=set();out=np.zeros_like(m)
 for y,x in zip(*np.where(m)):
    if(y,x) in seen:continue
    q=[(int(y),int(x))];seen.add((y,x));j=0
    while j<len(q):
       u,v=q[j];j+=1
       for a,b in ((u+1,v),(u-1,v),(u,v+1),(u,v-1)):
          if 0<=a<H and 0<=b<W and m[a,b]and(a,b)not in seen:seen.add((a,b));q.append((a,b))
    if len(q)>=4:
       for a,b in q:out[a,b]=1
 return out
def interventions(im,token):
 rng=np.random.default_rng(int(token[:16],16));yy=int(rng.integers(0,H-3+1));xx=int(rng.integers(0,W-4+1));target=np.zeros((H,W),bool);target[yy:yy+3,xx:xx+4]=1;y,x=yy*8,xx*8;crop=im[y:y+24,x:x+32].astype(float);low=float(rng.integers(70,171));t,s=np.indices((24,32));pattern=np.clip(low+46*np.sin((s+1.6*t)*.43)+23*np.cos((1.3*s-t)*.29),0,255)
 r={'C':im.copy(),'D':np.rint(.55*im+12).astype(np.uint8)}
 for name,fill in [('A',low+1.5*np.sin(t*.13)),('B',pattern),('T',.65*crop+.35*pattern)]:
    out=im.copy();out[y:y+24,x:x+32]=np.rint(fill).astype(np.uint8);r[name]=out
 return r,target
def classify(z,thr):return {a:connected(v>thr[a])for a,v in z.items()}
def calc(d):
 res={}
 for a,items in d['counts'].items():
    res[a]={}
    for k,z in items.items():
       div=lambda n,v:n/v if v else None;res[a][k]={**z,'f1':div(2*z['tp'],2*z['tp']+z['fp']+z['fn']),'false_cells':div(z['fp'],z['clear']),'false_photos':div(z['warn_photos'],z['n']),'inside_hit':div(z['inside_warn'],z['inside']),'outside_warn':div(z['outer_warn'],z['outer'])}
 f=res['F'];l=res['L'];flags=[f['C']['false_cells']<=.01,f['C']['false_photos']<=.10,all(f[k]['f1']>=.70 for k in 'AB'),f['B']['f1']>=l['B']['f1']+.10,all(f[k]['inside_hit'] is not None and f[k]['inside_hit']>=.75 and f[k]['outside_warn']<=.02 for k in 'AB'),f['T']['f1']>=.50 and f['D']['false_cells']<=.02]
 return dict(methods=res,criteria=flags)

