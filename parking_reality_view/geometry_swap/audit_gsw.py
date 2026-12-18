from gs_io import *
from scipy.optimize import linear_sum_assignment
from collections import Counter
import numpy as np
def best(v,w,cut):
 cost=np.zeros((len(v),len(w)));ok=np.zeros(cost.shape,bool)
 for i,(x,y,X,Y) in enumerate(v):
  for j,(u,vv,U,V) in enumerate(w):
   q=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,vv));s=(X-x)*(Y-y)+(U-u)*(V-vv)-q
   if s>0 and q>=cut*s:cost[i,j]=1+min(len(v),len(w))+q/s;ok[i,j]=1
 a,b=linear_sum_assignment(cost,maximize=True);return {int(i):int(j) for i,j in zip(a,b) if ok[i,j]}
def main():
 import torch
 C.mkdir(exist_ok=True);os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(C/'settings'));assert sha(YWEIGHT)==PIN;from ultralytics import YOLO
 mod=YOLO(str(YWEIGHT));mod.model.end2end=True;old=json.loads(DET.read_bytes());res=json.loads((O/'results.json').read_bytes());seals=json.loads((C/'sealed.json').read_bytes());checked=Counter();gtall=Counter()
 with zipfile.ZipFile(IMG) as zi,zipfile.ZipFile(LAB) as zl:
  for c in range(6):
   ff=C/f'cam-{c}.json';assert sha(ff)==seals[str(c)];pack=json.loads(ff.read_bytes());j0=11+17*c;rr=mod.predict(image(zi,c,j0+122),imgsz=960,conf=.25,iou=.6,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];k=0
   for i,b in enumerate(rr.boxes.data.cpu().numpy()):
    if int(b[5])!=2:continue
    assert np.allclose(b[:4],pack[j0]['y'][k],rtol=0,atol=1e-4);mask=rr.masks.data[i].cpu().numpy()>0;rows=np.flatnonzero(mask.any(1));cols=np.flatnonzero(mask.any(0));m=[cols[0],rows[0],cols[-1]+1,rows[-1]+1] if len(rows) else b[:4];assert np.allclose(m,pack[j0]['m'][k],rtol=0,atol=1e-4);k+=1
   assert k==len(pack[j0]['y']);checked['replayed_frames']+=1;checked['replayed_vehicle_extents']+=k;tot=Counter()
   for j,t in enumerate(pack):
    orig=asbox(old[f'{c}:{j}:-1']).tolist();y=t['y'];m=t['m'];corr=best(orig,y,.3);assert sorted(corr.items())==[tuple(v) for v in t['join']];arm={'O':orig,'Y':y,'X':[y[corr[i]] if i in corr else b for i,b in enumerate(orig)],'B':[[.5*(x+y1) for x,y1 in zip(b,y[corr[i]])] if i in corr else b for i,b in enumerate(orig)],'M':[m[corr[i]] if i in corr else b for i,b in enumerate(orig)]};gt=targets(zl,c,j+122);tot['annotations']+=len(gt);tot['frames']+=1;tot['linked_models']+=len(corr);tot['fallback']+=t['fallback']
    for cut in [.5,.75]:
     r={a:best(v,gt,cut) for a,v in arm.items()}
     for a,z in r.items():tot[f'{a}_hit{int(100*cut)}']+=len(z)
     checked['geometry_matchings']+=5
     if cut==.5:
      for a,v in arm.items():tot[a+'_issued']+=len(v)
      om,xm=r['O'],r['X'];tot['lost_gt']+=len(set(om.values())-set(xm.values()));tot['gained_gt']+=len(set(xm.values())-set(om.values()));tot['same_source_different_gt']+=sum(1 for i,v in om.items() if i in xm and xm[i]!=v);tot['old_unmatched_supported_by_other_model']+=sum(i not in om for i in corr)
   assert tot==Counter(res['by_camera'][str(c)]);gtall.update(tot)
 assert gtall==Counter(res['total']);out=dict(mismatches=0,**checked);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()
