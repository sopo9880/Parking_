from pathlib import Path
import os,sys,json,tarfile,hashlib
from collections import defaultdict,Counter
from rescue import *
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/guarded-footprint-rescue';S=Path(os.environ['LOCALAPPDATA'])/'ParkingGuardedFootprintRescue01';sys.path.insert(0,str(R/'vehicle_masks'))
from data import META,WEIGHTS,LAB,fixed,pack
from registry import meta_doc
from public_replay import decode
PINS={'pucpr':'1a08a39c53e2c8eed19a54edd4e2d91135e8632e859786b5c26b829774127f4c','ufpr04':'6a3831bb5af85685942cd4a018e3dcef1ccca2043f870f8f7d6f2b571308e977'}
def hs(b):return hashlib.sha256(b).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def wr(p,x):p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((json.dumps(x,sort_keys=True,separators=(',',':'))+'\n').encode())
def arch(g):return fixed(META/f'annotations/original/cars/PKLot/{g}_cars.tar.xz',PINS[g])
def code():return {n:hs((P/n).read_bytes())for n in('protocol.md','rescue.py','experiment.py')}
def pick(g):
 with tarfile.open(arch(g))as t:
  member,=[m for m in t if m.isfile()and m.name.endswith('.json')];txt=t.extractfile(member).read().decode('utf8')
 rows,_=json.JSONDecoder().raw_decode(txt[txt.index('[',txt.index('"images"')):]);rows.sort(key=lambda r:(r['date'],r['time'],r['id']));used={rows[(2*i+1)*len(rows)//512]['id']for i in range(256)};by=defaultdict(list)
 for r in rows:
  if r['id']not in used:by[str(r['date'])].append(r)
 days=sorted(by,key=lambda d:hs(('GFR01 day '+g+' '+d).encode()))[:24];sel=[min(by[d],key=lambda r:hs(('GFR01 photo '+g+' '+str(r['id'])).encode()))for d in days];assert len(sel)==24;return sel
def freeze():
 os.environ['YOLO_AUTOINSTALL']='false';os.environ['YOLO_OFFLINE']='true'
 from ultralytics import YOLO
 from inference import Pipeline
 from types import SimpleNamespace
 import torch,ultralytics
 models={k:YOLO(str(fixed(*WEIGHTS[k])))for k in 'YV'};models['Y'].model.end2end=True;assert all([q.names[i]for i in(2,3,5,7)]==['car','motorcycle','bus','truck']for q in models.values());eng=SimpleNamespace(yolo=models);hashes=[];pixels=set();dex=[]
 for g in sorted(PINS):
  for i,im in enumerate(pick(g)):
   f=(META/im['file_name']).resolve();assert f.is_relative_to(META.resolve());b=f.read_bytes();frame=decode(b);pix=hs(frame.tobytes());assert pix not in pixels and frame.shape==(720,1280,3);pixels.add(pix);out={}
   for k in 'YHV':
    with torch.inference_mode():bx,ms=Pipeline.detect(eng,frame,k)
    out[k]=dict(boxes=bx.tolist(),masks=[pack(a)for a in ms])
   sel=choose(*[out[k]['boxes']for k in 'YHV']);path=S/f'{g}-{i}.json';wr(path,dict(source=g,index=i,photo=pix,sha=hs(b),key=im['id'],result=out,select=sel));hashes.append(hs(path.read_bytes()));dex.append([g,i,im['id']])
  print('inference',g,len(hashes),flush=True)
 wr(S/'index.json',dex);wr(O/'seal.json',dict(photos=48,passes=144,days_per_site=24,inputs=hs(''.join(sorted(pixels)).encode()),records=hs(''.join(hashes).encode()),index=hs((S/'index.json').read_bytes()),code=code(),weights={k:WEIGHTS[k][1]for k in 'YV'},versions=[str(torch.__version__),str(ultralytics.__version__)]));print('FROZEN',len(hashes),flush=True)
def score():
 sys.path.insert(0,str(LAB/'deps'));from geometry import polygon,blob,allowed,boxes_xyxy,intersections
 s=rd(O/'seal.json');assert s['code']==code()and hs((S/'index.json').read_bytes())==s['index'];ix=rd(S/'index.json');assert hs(''.join(hs((S/f'{g}-{i}.json').read_bytes())for g,i,_ in ix).encode())==s['records'];rows=[]
 for g in sorted(PINS):
  ds=meta_doc(arch(g));ims={x['id']:x for x in ds['images']};refs=defaultdict(list)
  for a in ds['annotations']:refs[a['image_id']].append(a)
  for site,i,id0 in ix:
   if site!=g:continue
   q=rd(S/f'{g}-{i}.json');assert id0==q['key'];z=ims[id0].get('annotationsRectangle');raw=refs[id0];gb=boxes_xyxy(raw);keep=np.where(allowed(gb,z,False))[0];gb=gb[keep];assert all(not raw[j].get('iscrowd')for j in keep);gm=[polygon(raw[j]['segmentation'],(720,1280))for j in keep];area=np.array([k.area for k in gm],int);sm=area<1024;f=q['result'];sel=q['select'];assert sel==choose(*[f[k]['boxes']for k in 'YHV']);box={};mask={};inter={};bxm={};use={}
   for k in 'YH':
    b=np.array(f[k]['boxes']).reshape(-1,4);use[k]=np.flatnonzero(allowed(b,z,False));box[k]=b[use[k]];mm=[blob(f[k]['masks'][j],(720,1280))for j in use[k]];inter[k]=mt=intersections(mm,gm);un=np.array([u.area for u in mm])[:,None]+area[None,:]-mt;mask[k]=np.divide(mt,un,out=np.zeros_like(un,float),where=un>0);bxm[k]=iou(box[k],gb)
   arms={};base=match(mask['Y'],.5);miss=sorted(set(range(len(gb)))-set(base.values()))
   for a in 'YHADX':
    v=Counter(images=1,truth=len(gb),small_truth=int(sm.sum()),base_missing_area=int(area[miss].sum()));stand=a in 'YH';k=a if stand else 'Y';inds=[]if stand else [j for j,orig in enumerate(use['H'])if orig in sel[a]];v['pred']=len(box[k])+len(inds);v['add']=len(inds);v['count_error']=abs(v['pred']-len(gb))
    for name,mat,thr in [('m50',mask,.5),('m75',mask,.75),('b50',bxm,.5)]:
     old=match(mat[k],thr);new={}if stand else extra(mat['Y'],mat['H'],inds,thr)[1];v[name]=len(old)+len(new)
     if name=='m50':
      known=set(old.values());v['small50']=int(sm[list(known|set(new.values()))].sum());v['new50']=len(new);v['newsmall50']=int(sm[list(new.values())].sum());v['new_area']=int(area[list(new.values())].sum());v['new_intersection']=sum(int(inter['H'][j,t])for j,t in new.items());bad=set(inds)-set(new);v['extra_uncredited']=len(bad);v['extra_old_compatible']=sum(any(mask['H'][j,t]>=.5 for t in known)for j in bad)
    arms[a]=dict(v)
   rows.append(dict(site=g,unit=i,arms=arms))
 res=summary(rows);wr(O/'measurements.json',rows);wr(O/'summary.json',res);print(res)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
