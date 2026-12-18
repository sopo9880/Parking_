from pathlib import Path
import sys,os,json
P=Path(__file__).resolve().parent;ROOT=P.parent;O=ROOT/'reports'/'mask-duplicate-guard';S=Path(os.environ.get('MDG01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingMaskDuplicateGuard01'))
sys.path.insert(0,str(ROOT/'error_review_replication'));import err_common as old
from err_common import sha,canonical,put,LAB,group
from data import source,fixed,fetch,WEIGHTS,canvas
from mdg import decide,np
import cv2
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(S/'ultralytics'))
def subset():
 rows,g=old.subset();excluded={i for ids in g.values()for i in ids};bins={}
 for i,r in enumerate(rows):
    if i not in excluded:bins.setdefault(group(r),[]).append((sha(('MDG01:'+r['pixel']).encode()),i))
 out={k:[i for _,i in sorted(a)[:20]]for k,a in bins.items()};assert len(out)==12 and all(not excluded.intersection(v) for v in out.values());return rows,out
def main():
 import torch,ultralytics
 from ultralytics import YOLO
 rr,groups=subset();binary,rows=source('public');assert rows==rr;cv2.setNumThreads(1);torch.set_num_threads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and torch.__version__=='2.11.0+cu128' and ultralytics.__version__=='8.4.191'
 net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;records={};code={n:sha((P/n).read_bytes())for n in ['observe.py','mdg.py','score.py']}
 with binary.open('rb') as fi,torch.inference_mode():
    for k,ids in groups.items():
       for i in ids:
          r=rows[i];f=S/'records'/f'{i}.json'
          if not f.exists():
             im,=fetch(fi,r);v=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());assert v['pixel']==r['pixel'] and v['index']==i and v['part']==0;res=net.predict(im,imgsz=960,conf=.25,iou=.6,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];assert net.predictor.model.fp16;b=res.boxes.xyxy.cpu().numpy().astype(float);conf=res.boxes.conf.cpu().numpy().astype(float)
             masks=res.masks.data.cpu().numpy().astype(bool) if res.masks is not None else np.empty((0,*im.shape[:2]),bool);assert np.array_equal(b,np.array(v['out']['boxes']['Y']).reshape(-1,4));assert masks.shape==(len(b),*im.shape[:2]) and all(np.array_equal(g,canvas(item,im.shape[:2]))for g,item in zip(masks,v['out']['masks']['Y'],strict=True))
             keep,edges,count=decide(b,masks,conf);put(f,canonical(dict(b=b.tolist(),keep=keep,edges=edges,checks=count,code=code,pixel=r['pixel'])))
          raw=f.read_bytes();z=json.loads(raw);assert z['code']==code and r['pixel']==z['pixel'];records[str(i)]=sha(raw)
       print(k,len(ids),flush=True)
 seal=dict(records=records,code=code,engine=[torch.__version__,ultralytics.__version__,WEIGHTS['Y'][1]]);put(S/'seal.json',canonical(seal));put(O/'seal.json',canonical(dict(records=len(records),hash=sha(canonical(seal)),code=code,engine=seal['engine'])));print('sealed',len(records))
if __name__=='__main__':main()
