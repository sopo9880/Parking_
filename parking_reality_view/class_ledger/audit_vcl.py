from vcl_io import *
import math
from collections import Counter
from scipy.optimize import linear_sum_assignment
def ratio(m):
 n,x,y,a,b,d=m
 if n<10:return 0.
 v=n*a-x*x;w=n*d-y*y;k=n*b-x*y;disc=math.hypot(v-w,2*k);hi=(v+w+disc)/2;lo=(v+w-disc)/2
 return math.sqrt(hi/lo) if lo>1e-7 else 0.
def altmatch(bb,gg):
 if not bb or not gg:return {}
 # costs computed with scalar coordinates; real matches must beat unmatched dummy nodes
 cost=np.zeros((len(bb),len(gg)+len(bb)),float)
 for a,(x1,y1,x2,y2) in enumerate(bb):
  for b,(l,t,r,d) in enumerate(gg):
   w=max(0,min(x2,r)-max(x1,l));h=max(0,min(y2,d)-max(y1,t));inter=w*h;union=(x2-x1)*(y2-y1)+(r-l)*(d-t)-inter
   if union>0 and inter*2>=union:cost[a,b]=-(max(len(bb),len(gg))+2+inter/union)
 aa,zz=linear_sum_assignment(cost);return {int(a):int(b) for a,b in zip(aa,zz) if cost[a,b]<0}
def readlab(z,c,i,typ):
 try:b=z.read(f'bounding_boxes_EPFL_cross/gt_files242_{typ}/visible_frame/det_frame{i}_cam{c}.txt')
 except KeyError:return []
 return [list(map(float,line.split())) for line in b.splitlines() if line.strip()]
def main():
 import cv2
 src=json.loads((O/'results.json').read_bytes());n=0;count=0;episodes={};maskn=0
 with zipfile.ZipFile(LAB) as z:
  for early in (True,False):
   key='early' if early else 'late';frames={};allc=Counter()
   for c in range(6):
    sums=Counter();data=json.loads((D/f'cam-{c}.json').read_bytes())
    for j,rows in enumerate(data,1):
     if (j<=121)!=early:continue
     car,bus=[readlab(z,c,j,t) for t in ('car','bus')];groups={'C':[],'S':[],'G':[],'W':[],'T':[],'U':[],'V':[]};sums['frames']+=1;sums['true_car']+=len(car);sums['true_bus']+=len(bus)
     for i,(typ,b,m) in enumerate(rows):
      k=['V'];maskn+=1
      if typ==2:k+=['C','U']
      elif typ==5:k+=list('SGWTU')
      elif typ==7:
       k+=['T'];bw=b[2]-b[0];bh=b[3]-b[1]
       if ratio(m)>=2.2:k+=['G']
       if min(bw,bh)>0 and max(bw,bh)>=2.2*min(bw,bh):k+=['W']
      else:raise AssertionError(typ)
      for v in k:groups[v].append(i)
     refs={}
     for v,ii in groups.items():
      tar=car if v=='C' else car+bus if v in 'UV' else bus;mp=altmatch([rows[i][1] for i in ii],tar);refs[v]=set(mp.values());sums[v+'_issued']+=len(ii);sums[v+'_hit']+=len(mp);n+=1
      if v=='V':
       for a,i in enumerate(ii):
        b=mp.get(a);t='na' if b is None else ('bus' if b>=len(car) else 'car');sums[f'V_class{rows[i][0]}_{t}']+=1
     for v in 'GWT':
      sums[v+'_gained']+=len(refs[v]-refs['S']);sums[v+'_lost']+=len(refs['S']-refs[v]);sums[v+'_delta_unassigned']+=len(groups[v])-len(groups['S'])-len(refs[v])+len(refs['S'])
     if bus:frames[j]=frames.get(j,0)+len(refs['G']-refs['S'])
    assert sums==Counter(src['cameras'][key+'_'+str(c)]),(key,c);allc.update(sums)
   assert allc==Counter(src['phases'][key]);starts=sorted(j for j in frames if j-1 not in frames);pos=0
   for j in starts:
    g=0
    while j in frames:g+=frames[j];j+=1
    pos+=g>0
   assert src['episodes'][key]==dict(labeled_runs=len(starts),G_gained_runs=pos,labeled_frames=len(frames))
 D.mkdir(exist_ok=True);os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(D/'settings'))
 from ultralytics import YOLO
 model=YOLO(str(YWEIGHT));model.model.end2end=True
 with zipfile.ZipFile(IMG) as z:
  for c,j in enumerate([198,198,169,184,200,213]):
   rows=json.loads((D/f'cam-{c}.json').read_bytes())[j-1];im=image(z,c,j);q=model.predict(im,imgsz=640,conf=.25,iou=.60,classes=[2,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];assert len(q.boxes)==len(rows)
   for i,(typ,box,mm) in enumerate(rows):
    bb=q.boxes.data[i].cpu().numpy();assert int(bb[5])==typ and np.max(abs(bb[:4]-box))<1e-4;mo=cv2.moments((q.masks.data[i].cpu().numpy()>0).astype('uint8'),binaryImage=True);assert [round(mo[k]) for k in ('m00','m10','m01','m20','m11','m02')]==mm;count+=1
 out=dict(mismatches=0,independently_matched=n,verified_moment_rows=maskn,replayed_frames=6,replayed_masks=count);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()

