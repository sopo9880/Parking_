from itertools import combinations
from collections import Counter
import numpy as np
def fit(rows):
 y=[];h=[]
 for b in rows:
  for x,t,r,v in b:
   if v>t:y.append((v+t)/1440);h.append(v-t)
 y=np.asarray(y);h=np.asarray(h);bins=np.clip((y*8).astype(int),0,7);means=[((i+.5)/8,float(np.median(np.log(h[bins==i]))))for i in range(8)if np.sum(bins==i)>=5]
 if len(means)<3:return 0.,len(means),len(y)
 beta=np.median([(v2-v1)/(y2-y1)for(y1,v1),(y2,v2)in combinations(means,2)]);return float(np.clip(beta,-np.log(4),np.log(4))),len(means),len(y)
def forward(y,b):return np.asarray(y)if abs(b)<1e-10 else np.expm1(-b*np.asarray(y))/np.expm1(-b)
def inverse(y,b):return np.asarray(y)if abs(b)<1e-10 else -np.log1p(np.asarray(y)*np.expm1(-b))/b
def prepare(frame,b):
 if abs(b)<1e-10:return frame
 import cv2
 h,w=frame.shape[:2];Y=np.broadcast_to((inverse((np.arange(h)+.5)/h,b)*h-.5)[:,None],(h,w)).astype(np.float32);X=np.broadcast_to(np.arange(w)[None,:],(h,w)).astype(np.float32);return cv2.remap(frame,X,Y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def restore(boxes,masks,h,b):
 out=boxes.copy()
 if len(out):out[:,[1,3]]=h*inverse(np.clip(out[:,[1,3]]/h,0,1),b)
 rows=np.clip(np.floor(h*forward((np.arange(h)+.5)/h,b)).astype(int),0,h-1);return out,masks[:,rows,:]
def summary(rs):
 totals={}
 for g in sorted({r['site']for r in rs})+['all']:
  rows=[r for r in rs if g=='all'or r['site']==g];totals[g]={a:dict(sum((Counter(v['arms'][a])for v in rows),Counter()))for a in 'YTAR'}
 def val(g,a,n):return totals[g][a].get(n,0)
 def f1(g,a):return 2*val(g,a,'m50')/(val(g,a,'truth')+val(g,a,'pred'))
 sites=[g for g in totals if g!='all'];sv=lambda a,n:val('all',a,n);sm=sv('Y','small_truth');large=sv('Y','m50')-sv('Y','small50')
 gates=[sm>0 and 100*(sv('A','small50')-sv('Y','small50'))>=5*sm,all(f1(g,'A')>f1(g,'Y')for g in sites),large>0 and 100*(large-sv('A','lost_large'))>=97*large,all(val(g,'A','gained')>val(g,'A','lost')for g in sites),sv('A','small50')>max(sv('T','small50'),sv('R','small50')),all(val(g,'A','count_error')<val(g,'Y','count_error')for g in sites)]
 return dict(totals=totals,gates=gates)

