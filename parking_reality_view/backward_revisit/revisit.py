import math,hashlib
def sample(ids,cohort,site,frame):
    score=lambda i:hashlib.sha256(f'BRV01|{cohort}|{site}|{frame}|{i}'.encode()).digest()
    return sorted(ids,key=score)[:2]
def clip_axis(l,r,m,limit):
    n=min(limit,max(m,int(math.ceil(4*(r-l)))));j=round((l+r-n)/2);j=int(max(0,min(limit-n,j)));return j,j+n
def window(b,shape):
    x,y,X,Y=b;l,r=clip_axis(x,X,128,shape[1]);t,d=clip_axis(y,Y,96,shape[0]);return l,t,r,d
def iou(a,b):
    l,t,r,d=a;x,y,X,Y=b;v=max(0,min(r,X)-max(l,x))*max(0,min(d,Y)-max(t,y));u=(r-l)*(d-t)+(X-x)*(Y-y)-v;return v/u if u>0 else 0.
def keep(before,after):
    return {'F':after,'R':not before,'D':after and not before}

