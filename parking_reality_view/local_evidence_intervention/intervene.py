"""Image-only localized perturbations. Match sham shape exactly, not just its area."""
import numpy as np,cv2
def indices(conf):
 v=sorted(range(len(conf)),key=lambda i:(float(conf[i]),i))
 return list(dict.fromkeys(v[:2]+([sorted(range(len(conf)),key=lambda i:(-float(conf[i]),i))[0]] if v else [])))
def masks(mask,union):
 t=cv2.dilate(mask.astype(np.uint8),np.ones((3,3),np.uint8))
 if not t.any():return None
 x,y,w,h=cv2.boundingRect(t);H,W=t.shape;cut=t[y:y+h,x:x+w].astype(bool)
 cand=[]
 for yy in sorted({0,(H-h)//2,H-h}):
    for xx in sorted({0,(W-w)//2,W-w}):
       if np.any(t[yy:yy+h,xx:xx+w][cut]):continue
       overlap=int(np.count_nonzero(union[yy:yy+h,xx:xx+w][cut]));cand.append((overlap,-((xx-x)**2+(yy-y)**2),yy,xx))
 if not cand:return None
 overlap,_,yy,xx=min(cand);m=np.zeros_like(t);m[yy:yy+h,xx:xx+w]=cut
 assert t.sum()==m.sum() and not np.any(t&m)
 return t,m,overlap
def erase(im,m):
 a=cv2.inpaint(im,m,3,cv2.INPAINT_TELEA);assert a.shape==im.shape and np.array_equal(im[m==0],a[m==0]);return a
def iou(a,b):
 x=max(a[0],b[0]);y=max(a[1],b[1]);r=min(a[2],b[2]);v=min(a[3],b[3]);inter=max(0,r-x)*max(0,v-y);den=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
 return inter/den if den>0 else 0.
