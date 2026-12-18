from pathlib import Path
import os,sys,json,tarfile,hashlib
from collections import defaultdict,Counter
from warp import *
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/adaptive-row-sampling';S=Path(os.environ['LOCALAPPDATA'])/'ParkingAdaptiveRowSampling01';sys.path.insert(0,str(R/'guarded_footprint_rescue'));import importlib.util
q=importlib.util.spec_from_file_location('gfr_backend',R/'guarded_footprint_rescue/experiment.py');gfr=importlib.util.module_from_spec(q);q.loader.exec_module(gfr);hs,wr,rd=gfr.hs,gfr.wr,gfr.rd
def code():return {n:hs((P/n).read_bytes())for n in('warp.py','experiment.py','protocol.md')}
def group(g):
 src=gfr.arch(g)
 with tarfile.open(src)as t:mem,=[m for m in t if m.isfile()and m.name.endswith('.json')];txt=t.extractfile(mem).read().decode('utf8')
 imgs,_=json.JSONDecoder().raw_decode(txt[txt.index('[',txt.index('"images"')):]);imgs.sort(key=lambda r:(r['date'],r['time'],r['id']));exclude={imgs[(2*j+1)*len(imgs)//512]['id']for j in range(256)};old=gfr.pick(g);exclude.update(row['id']for row in old)
 cal=sorted(enumerate(old),key=lambda p:(p[1]['date'],p[1]['time']))[:8];data=[]
 for i,row in cal:
  v=rd(gfr.S/f'{g}-{i}.json');assert v['key']==row['id'];data.append(v['result']['Y']['boxes'])
 beta,bins,det=fit(data);maxday=max(tuple(r['date'])for i,r in cal);by=defaultdict(list)
 for row in imgs:
  day=tuple(row['date'])
  if day>maxday and row['id']not in exclude:by[day].append(row)
 days=sorted(by,key=lambda d:hs(('ARS01 day '+g+' '+str(d)).encode()))[:16];out=[min(by[d],key=lambda r:hs(('ARS01 photo '+g+' '+str(r['id'])).encode()))for d in days];assert len(out)>0 and len(days)==len(set(days));return dict(beta=beta,bins=bins,calibration_detections=det,calibration_days=len(cal),evaluation_days=len(out)),out
def freeze():
 os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_OFFLINE']='true'
 from types import SimpleNamespace
 from ultralytics import YOLO
 from inference import Pipeline
 import torch,ultralytics
 s=rd(gfr.O/'seal.json');old=rd(gfr.S/'index.json');assert hs(''.join(hs((gfr.S/f'{g}-{i}.json').read_bytes())for g,i,_ in old).encode())==s['records'];net=YOLO(str(gfr.fixed(*gfr.WEIGHTS['Y'])));net.model.end2end=True;eng=SimpleNamespace(yolo={'Y':net});idx=[];hashes=[];srcs=set();sites={};passes=0
 for g in sorted(gfr.PINS):
  st,rows=group(g);sites[g]=st;b=st['beta']
  for j,row in enumerate(rows):
   f=(gfr.META/row['file_name']).resolve();assert f.is_relative_to(gfr.META.resolve());im=gfr.decode(f.read_bytes());sig=hs(im.tobytes());assert sig not in srcs and im.shape==(720,1280,3);srcs.add(sig);out={};sv={}
   for a,z in [('Y',0.),('T',float(np.log(3))),('A',b),('R',-b)]:
    if z not in sv:
     x=prepare(im,z)
     with torch.inference_mode():bx,m=Pipeline.detect(eng,x,'Y')
     bx,m=restore(bx,m,720,z);sv[z]=dict(boxes=bx.tolist(),masks=[gfr.pack(v)for v in m]);passes+=1
    out[a]=sv[z]
   path=S/f'{g}-{j}.json';wr(path,dict(key=row['id'],pixel=sig,arms=out));hashes.append(hs(path.read_bytes()));idx.append([g,j,row['id']])
  print(g,st,flush=True)
 wr(S/'index.json',idx);wr(O/'seal.json',dict(code=code(),sites=sites,photos=len(idx),passes=passes,records=hs(''.join(hashes).encode()),index=hs((S/'index.json').read_bytes()),selection=hs(''.join(sorted(srcs)).encode()),versions=[str(torch.__version__),str(ultralytics.__version__)],weights=gfr.WEIGHTS['Y'][1]));print('FROZEN',passes,flush=True)
def score():
 sys.path.insert(0,str(gfr.LAB/'deps'));from geometry import boxes_xyxy,polygon,blob,allowed,overlaps
 s=rd(O/'seal.json');assert code()==s['code']and hs((S/'index.json').read_bytes())==s['index'];ix=rd(S/'index.json');assert hs(''.join(hs((S/f'{g}-{i}.json').read_bytes())for g,i,_ in ix).encode())==s['records'];rs=[]
 for g in sorted(gfr.PINS):
  d=gfr.meta_doc(gfr.arch(g));ims={r['id']:r for r in d['images']};by=defaultdict(list)
  for it in d['annotations']:by[it['image_id']].append(it)
  for gg,i,key in ix:
   if gg!=g:continue
   z=ims[key].get('annotationsRectangle');rr=by[key];bb=boxes_xyxy(rr);sel=np.flatnonzero(allowed(bb,z,False));bb=bb[sel];m=[polygon(rr[j]['segmentation'],(720,1280))for j in sel];small={k for k,v in enumerate(m)if v.area<1024};v=rd(S/f'{g}-{i}.json');assert key==v['key'];aout={};base=set()
   for a in 'YTAR':
    u=v['arms'][a];bx=np.asarray(u['boxes']).reshape(-1,4);ids=np.flatnonzero(allowed(bx,z,False));p=[blob(u['masks'][j],(720,1280))for j in ids];mat=overlaps(p,m);hit=set(gfr.match(mat,.50).values());n=len(hit)
    if a=='Y':base=hit
    add=hit-base;lost=base-hit;aout[a]=dict(images=1,truth=len(m),small_truth=len(small),pred=len(ids),m50=n,m75=len(gfr.match(mat,.75)),b50=len(gfr.match(gfr.iou(bx[ids],bb),.5)),small50=len(small&hit),gained=len(add),lost=len(lost),gained_small=len(add&small),lost_small=len(lost&small),lost_large=len(lost-small),count_error=abs(len(ids)-len(m)))
   rs.append(dict(site=g,unit=i,arms=aout))
 wr(O/'measurements.json',rs);res=summary(rs);wr(O/'summary.json',res);print(res,flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
