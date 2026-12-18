"""BS01 bounded, geometry-only packets (little endian). No identity, no RGB."""
import struct,zlib,math
import numpy as np
import cv2
HEAD=struct.Struct('<BBHHHHH')
TAGS={'B':0,'G':1,'H':2,'V':3,'L':4}
CACHE={}
def indices(n,k):
    key=n,k
    if key not in CACHE:CACHE[key]=((2*np.arange(n)+1)*k//(2*n)).clip(0,k-1)
    return CACHE[key]
def quality(a,b):
    i=cv2.countNonZero(cv2.bitwise_and(a,b)); u=cv2.countNonZero(a)+cv2.countNonZero(b)-i
    return i/u if u else 1.
def forward(m,kind,k):
    if kind=='B':return b''
    if kind=='L':return zlib.compress(np.packbits(m).tobytes(),6)
    if kind=='G':
        avg=cv2.resize(m.astype(np.float32),(k,k),interpolation=cv2.INTER_AREA)
        return np.packbits(avg>=.5).tobytes()
    a=m if kind=='H' else m.T
    h,w=a.shape;s=k*k//16;lines=a[indices(s,h)]
    non=lines.any(1);lo=lines.argmax(1);hi=w-1-lines[:,::-1].argmax(1)
    out=np.zeros((s,2),np.uint8)
    out[:,0]=np.rint(lo*254/max(w-1,1)).astype('uint8')
    out[:,1]=np.rint(hi*254/max(w-1,1)).astype('uint8')
    out[~non]=255
    return out.tobytes()
def pack(m,kind,k=20,xy=(0,0)):
    h,w=m.shape
    if kind not in TAGS or k not in (8,16,20) or not(0<h<=65535 and 0<w<=65535):raise ValueError('geometry')
    raw=forward(m,kind,k)
    return HEAD.pack(1,TAGS[kind],*xy,w,h,len(raw))+raw
def unpack(packet,k=20):
    if len(packet)<12:raise ValueError('short')
    version,tag,x,y,w,h,n=HEAD.unpack_from(packet);buf=packet[12:]
    if version!=1 or not w or not h or n!=len(buf):raise ValueError('wire')
    if tag==0 and n==0:return x,y,np.ones((h,w),np.uint8)
    if tag==4:
        raw=zlib.decompress(buf)
        if len(raw)!=(w*h+7)//8:raise ValueError('length')
        return x,y,np.unpackbits(np.frombuffer(raw,np.uint8),count=w*h).reshape(h,w)
    if k not in (8,16,20) or n!=k*k//8:raise ValueError('size')
    if tag==1:
        g=np.unpackbits(np.frombuffer(buf,np.uint8)).reshape(k,k)
        return x,y,g[indices(h,k)[:,None],indices(w,k)]
    if tag not in (2,3):raise ValueError('tag')
    hh,ww=(h,w) if tag==2 else (w,h)
    a=np.frombuffer(buf,np.uint8).reshape(-1,2)[indices(hh,n//2)].astype(np.int64)
    lo=np.rint(a[:,0]*max(ww-1,0)/254).astype(int); hi=np.rint(a[:,1]*max(ww-1,0)/254).astype(int)
    col=np.arange(ww)
    mask=((a[:,0,None]!=255)&(col>=lo[:,None])&(col<=hi[:,None])).astype(np.uint8)
    return x,y,np.ascontiguousarray(mask if tag==2 else mask.T)
def choose(m,k=20,xy=(0,0)):
    options={a:pack(m,a,k,xy) for a in 'GHV'}
    q={a:quality(m,unpack(v,k)[2]) for a,v in options.items()}
    best=max(q,key=q.get)
    return best,options[best],q
def boundary(m,p):
    ker=np.ones((3,3),np.uint8)
    def edge(a):return a-cv2.erode(a,ker,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    a,b=edge(m),edge(p);na=cv2.countNonZero(a);nb=cv2.countNonZero(b)
    if not na or not nb:return float(na==nb)
    hit1=cv2.countNonZero(a & cv2.dilate(b,ker))/na;hit2=cv2.countNonZero(b & cv2.dilate(a,ker))/nb
    return 2*hit1*hit2/(hit1+hit2) if hit1+hit2 else 0.
def topo(m):
    c,h=cv2.findContours(m,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    return bool(h is not None and (len(c)>1))
