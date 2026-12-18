"""Independent row-major decoder; separate midpoint and nearest-even arithmetic."""
import numpy as np,struct,zlib
def alternate(p,k=20):
    v,t,x,y,w,h,n=struct.unpack('<BBHHHHH',p[:12]); raw=p[12:]
    assert v==1 and len(raw)==n
    if t==0:return np.ones((h,w),dtype='uint8')
    if t==4:return np.unpackbits(np.frombuffer(zlib.decompress(raw),'u1'),count=h*w).reshape(h,w)
    def map_(length,count):return np.floor((np.arange(length)+.5)/(length/count)+1e-12).astype(int).clip(0,count-1)
    if t==1:
        bits=np.unpackbits(np.frombuffer(raw,'u1')).reshape(k,k)
        return np.take(np.take(bits,map_(h,k),axis=0),map_(w,k),axis=1)
    rows,cols=(h,w) if t==2 else (w,h)
    pair=np.frombuffer(raw,'u1').reshape(-1,2)
    low,high=pair[map_(rows,len(pair))].T
    def nearest(u):
        num=u.astype('int64')*(cols-1);q,r=np.divmod(num,254)
        return q+(r>127)+((r==127)&((q%2)==1))
    out=((np.arange(cols)[None,:]>=nearest(low)[:,None]) & (np.arange(cols)[None,:]<=nearest(high)[:,None]) & (low[:,None]!=255)).astype('u1')
    return out if t==2 else out.T
