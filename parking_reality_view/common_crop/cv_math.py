import numpy as np
def dims(w):
 cw=int(.8*w);l=w-cw;u=cw;ww=u-l;left=(cw-ww)//2;return cw,l,u,left
def frame(x,arm,side):
 cw,l,u,pad=dims(x.shape[1]);s=side*l
 if arm=='K':return np.ascontiguousarray(x[:,s:s+cw]),s
 g=x[:,l:u]
 if arm=='C':return np.ascontiguousarray(g),l
 if arm!='P':raise ValueError(arm)
 z=np.full((x.shape[0],cw,3),114,np.uint8);z[:,pad:pad+u-l]=g;return z,l-pad
def globalize(bs,off):
 b=np.array(bs,float).reshape(-1,4).copy();b[:,[0,2]]+=off;return b
def prep_boxes(raw,w,h,roi):
 cw,l,u,pad=dims(w);b=np.asarray(raw,float).reshape(-1,4);c=(b[:,:2]+b[:,2:])/2;x0,y0,x1,y1=roi;yes=(c[:,0]>=max(l,x0))&(c[:,0]<min(u,x1))&(c[:,1]>=y0)&(c[:,1]<y1);b=b[yes].copy();edge=np.minimum(c[yes,0]-l,u-c[yes,0])<=.05*(u-l);b[:,[0,2]]=np.clip(b[:,[0,2]],l,u);b[:,[1,3]]=np.clip(b[:,[1,3]],0,h);assert np.all(b[:,2:]>b[:,:2]);return b,edge

