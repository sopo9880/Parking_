"""NR01 deterministic transform; XY rectangles use exclusive right/bottom."""
import cv2
def tiles(w,h):
    if min(w,h)<6:raise ValueError('too small')
    xs=[i*w//3 for i in range(4)];ys=[i*h//2 for i in range(3)]
    for t,b in zip(ys,ys[1:]):
        for l,r in zip(xs,xs[1:]):
            a,c=(r-l)//8,(b-t)//8
            yield (l,t,r,b),(max(0,l-a),max(0,t-c),min(w,r+a),min(h,b+c))
def owns(core,x,y):
    l,t,r,b=core
    return l<=x<r and t<=y<b
def seam(box,w,h):
    l,t,r,b=box
    return any(l<x<r for x in (w//3,2*w//3)) or t<h//2<b
def lowpass(f):
    h,w=f.shape[:2];scale=min(1.,960/max(w,h))
    g=cv2.resize(f,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    return cv2.resize(g,(w,h),interpolation=cv2.INTER_LINEAR)

