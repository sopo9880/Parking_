import struct,zlib,cv2,numpy as np
from collections import Counter
WHN=struct.Struct('>HHH');BOX=struct.Struct('>4H');SEED=struct.Struct('>hh');LEN=struct.Struct('>I')
def pack(m):return zlib.compress(np.packbits(m.astype(np.uint8).ravel()).tobytes(),6)
def un(b,n):
 if not n:return np.empty(0,np.uint8)
 return np.unpackbits(np.frombuffer(zlib.decompress(b),np.uint8),count=n)
def block(b):return LEN.pack(len(b))+b
def shape(mask):
 ys,xs=np.nonzero(mask)
 if not len(xs):return (0,0,0,0),(-1,-1)
 x,y=xs.min(),ys.min();w,h=xs.max()-x+1,ys.max()-y+1;bs=tuple(map(int,(x,y,w,h)));window=np.pad(mask[y:y+h,x:x+w],1)
 d=cv2.distanceTransform(window,cv2.DIST_L2,5)[1:-1,1:-1];sy,sx=np.unravel_index(d.argmax(),d.shape)
 return bs,(int(sx+x),int(sy+y))
def encode(masks,size):
 h,w=size;n=len(masks);hdr=WHN.pack(h,w,n);u=np.zeros((h,w),np.uint8)
 for m in masks:
    if m.shape!=(h,w) or not np.all((m==0)|(m==1)):raise ValueError('binary shape')
    u|=m
 union=block(pack(u));k=bytearray(hdr);e=bytearray(hdr+union);xpart=bytearray(hdr+union);r=bytearray(hdr+union)
 for m in masks:
    box,seed=shape(m);x,y,ww,hh=box;rect=BOX.pack(*box);item=m[y:y+hh,x:x+ww];diff=u[y:y+hh,x:x+ww]^item
    k.extend(rect+block(pack(item)if ww else b''));e.extend(SEED.pack(*seed));xpart.extend(rect);r.extend(rect+block(pack(diff)if np.any(diff) else b''))
 return {'K':bytes(k),'C':bytes(e),'E':bytes(e),'X':bytes(xpart),'R':bytes(r)}
def decode(tag,b):
 pos=0
 def take(s):
    nonlocal pos
    if s<0 or pos+s>len(b):raise ValueError('invalid length')
    v=b[pos:pos+s];pos+=s;return v
 def get(z):return z.unpack(take(z.size))
 def data():return take(get(LEN)[0])
 h,w,n=get(WHN);out=[]
 if tag not in 'KCEXR' or not h*w or h*w>16000000:raise ValueError('shape')
 if tag!='K':u=un(data(),h*w).reshape(h,w)
 if tag in 'KXR':
    for _ in range(n):
       x,y,ww,hh=get(BOX);v=np.zeros((h,w),np.uint8)
       if x+ww>w or y+hh>h:raise ValueError('box')
       if tag=='X':z=u[y:y+hh,x:x+ww]
       else:
          a=data()
          if tag=='K':z=un(a,ww*hh).reshape(hh,ww)
          else:
             z=u[y:y+hh,x:x+ww].copy()
             if a:z^=un(a,ww*hh).reshape(hh,ww)
       v[y:y+hh,x:x+ww]=z;out.append(v)
 else:
    pts=[get(SEED)for _ in range(n)];cc=cv2.connectedComponents(u,connectivity=8)[1];out=[np.zeros((h,w),np.uint8)for _ in range(n)];seeds={}
    for i,(x,y)in enumerate(pts):
       if(x,y)!=(-1,-1):
          if not(0<=x<w and 0<=y<h and u[y,x]):raise ValueError('seed')
          seeds.setdefault(cc[y,x],[]).append(i)
    for k,ids in seeds.items():
       yy,xx=np.where(cc==k)
       if len(ids)==1:out[ids[0]][yy,xx]=1
       elif tag=='E':
          # Integer distances, tie goes to the first transmitted instance.
          best=np.full(len(xx),2**62,np.int64);owner=np.zeros(len(xx),np.int32)
          for i in ids:
             x,y=pts[i];dist=(xx.astype(np.int64)-x)**2+(yy.astype(np.int64)-y)**2;better=dist<best;owner[better]=i;best[better]=dist[better]
          for i in ids:sel=owner==i;out[i][yy[sel],xx[sel]]=1
 if pos!=len(b):raise ValueError('trailing bytes')
 return out
def measure(masks,size):
 packets=encode(masks,size);c=Counter();c['frames']=1;c['objects']=len(masks);h,w=size;u=np.zeros(size,np.uint16)
 for m in masks:u+=m
 c['multi_pixels']=int((u>1).sum());c['extra_owners']=int((u-np.minimum(u,1)).sum());c['H_bytes']=1+min(len(packets['K']),len(packets['R']));c['H_R']=int(len(packets['R'])<len(packets['K']))
 for arm in 'KCEXR':
    pred=decode(arm,packets[arm]);c[arm+'_bytes']=len(packets[arm]);errs=0
    for a,b in zip(masks,pred,strict=True):
       area=int(a.sum());tp=int((a&b).sum());fp=int(b.sum())-tp;fn=area-tp;c[arm+'_tp']+=tp;c[arm+'_fp']+=fp;c[arm+'_fn']+=fn
       if area:
          den=tp+fp+fn;c[arm+'_nonempty']+=1;c[arm+'_high']+=int(10*tp>=9*den);c[arm+'_exact']+=int(not(fp or fn))
       errs+=int(bool(fp or fn))
    c[arm+'_exact_frames']=int(errs==0)
    if arm in 'KR'and errs:raise ValueError('identity reconstruction')
    if arm in 'CE'and c[arm+'_fn']<c['extra_owners']:raise ValueError('missing loss bound')
    if arm=='X'and c['X_fn']:raise ValueError('visible subset violated')
 return c
def verdict(d):
 s=d['sets'];f=s['field'];p=s['public']
 return [all(v['R_exact_frames']==v['frames']for v in s.values()),f['R_bytes']<=.85*f['K_bytes'],p['R_bytes']<=.85*p['K_bytes'],all(v['H_bytes']<=v['K_bytes']for v in s.values()),all(v['X_high']>=.98*v['X_nonempty']for v in s.values()),all(v['E_high']>=.9*v['E_nonempty']for v in s.values())]

