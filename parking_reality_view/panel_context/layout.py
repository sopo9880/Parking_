import numpy as np,cv2
def fit(im,t):
    h,w=im.shape[:2];s=t/max(w,h);a=max(1,round(s*w));b=max(1,round(s*h));x=(t-a)//2;y=(t-b)//2;tile=np.full((t,t,3),114,np.uint8);tile[y:y+b,x:x+a]=cv2.resize(im,(a,b),interpolation=cv2.INTER_AREA if s<=1 else cv2.INTER_LINEAR);return tile,(w,h,x,y,a,b)
def corner(j,t=480):return ((j%2)*t,(j//2)*t)
def grid(tiles):
    out=np.full((960,960,3),114,np.uint8)
    for j,z in enumerate(tiles):
        if z is not None:
            assert z.shape==(480,480,3);x,y=corner(j);out[y:y+480,x:x+480]=z
    return out
def recover(box,geometry,origin):
    q=np.asarray(box,dtype=float).reshape(-1,4);w,h,x,y,a,b=geometry;u,v=origin;x+=u;y+=v;cx=(q[:,0]+q[:,2])*.5;cy=(q[:,1]+q[:,3])*.5;q=q[(cx>=x)&(cx<x+a)&(cy>=y)&(cy<y+b)].copy()
    q[:,[0,2]]=(np.clip(q[:,[0,2]],x,x+a)-x)*w/a;q[:,[1,3]]=(np.clip(q[:,[1,3]],y,y+b)-y)*h/b
    return q

