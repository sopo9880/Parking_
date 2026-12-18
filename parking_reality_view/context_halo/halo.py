"""Equal-size tile pairs: actual context vs edge-replicated beyond a central crop."""
import cv2,numpy as np
def crops(w,h):
    if min(w,h)<6:raise ValueError('too small')
    for j in range(2):
        for i in range(3):
            l,r=i*w//3,(i+1)*w//3;t,b=j*h//2,(j+1)*h//2
            def pad(den):
                x,y=(r-l)//den,(b-t)//den
                return max(0,l-x),max(0,t-y),min(w,r+x),min(h,b+y)
            yield (l,t,r,b),pad(8),pad(2)
def paired(f,small,wide,k):
    x,y,r,b=small;l,t,u,v=wide
    assert l<=x<r<=u and t<=y<b<=v
    if k=='W':return np.ascontiguousarray(f[t:v,l:u])
    if k!='C':raise ValueError('arm')
    inner=f[y:b,x:r]
    a=cv2.copyMakeBorder(inner,y-t,v-b,x-l,u-r,cv2.BORDER_REPLICATE|cv2.BORDER_ISOLATED)
    assert a.shape[:2]==(v-t,u-l) and np.array_equal(a[y-t:b-t,x-l:r-l],inner)
    return a
def owns(core,box):
    l,t,r,b=core;x=(box[0]+box[2])*.5;y=(box[1]+box[3])*.5
    return l<=x<r and t<=y<b
def seam(box,w,h):
    l,t,r,b=box
    return l<w//3<r or l<2*w//3<r or t<h//2<b

