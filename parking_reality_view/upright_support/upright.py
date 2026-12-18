import numpy as np,cv2,math
def runs(g,n):
 g=np.asarray(g,bool);d=np.diff(np.r_[0,g,0].astype(int));s=np.flatnonzero(d==1);e=np.flatnonzero(d==-1);v=np.zeros(len(g),bool)
 for l,r in zip(s,e):
  if r-l>=n:v[l:r]=True
 return v
def parts(raw):
 a=(raw==87).astype(np.uint8);n,lab,stat,_=cv2.connectedComponentsWithStats(a,connectivity=8);v=np.zeros_like(a,bool);c=v.copy();count=0
 for i in range(1,n):
  x,y,w,h,_=map(int,stat[i]);sub=lab[y:y+h,x:x+w]==i
  if h<9:continue
  zz=np.where(sub.any(1),w-sub[:,::-1].argmax(1)-sub.argmax(1),0);good=runs((zz>0)&(zz<=max(3,int(h*.12))),max(4,math.ceil(h*.20)));sel=sub&good[:,None];v[y:y+h,x:x+w]|=sel;ny,nx=np.where(sub);order=np.lexsort((nx,-ny))[:int(sel.sum())];c[ny[order]+y,nx[order]+x]=True;count+=int(sel.any())
 assert not (v & ~a.astype(bool)).any() and v.sum()==c.sum();return v,c,n-1,count
def arms(raw,v,c):
 base=np.isin(raw,[93,42]);return dict(P=base,U=base|(raw==87),V=base|v,C=base|c)
def rates(tp,fp,fn):
 return dict(iou=tp/(tp+fp+fn) if tp+fp+fn else 0,precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0)

