import math
def roi(box,shape):
    h,w=shape;x,y,r,b=box
    if not all(math.isfinite(v) for v in box) or r<x or b<y:raise ValueError('invalid box')
    return max(0,min(w,math.floor(x)-2)),max(0,min(h,math.floor(y)-2)),max(0,min(w,math.ceil(r)+2)),max(0,min(h,math.ceil(b)+2))
def slices(n,k):
    if n<0 or k<1:raise ValueError('count')
    return [(j,min(n,j+k)) for j in range(0,n,k)]
def modes(i,r):
    a='FRG';s=(i+r)%3;return a[s:]+a[:s]

