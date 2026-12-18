from pathlib import Path
import sys,os,json
P=Path(__file__).resolve().parent;ROOT=P.parent;O=ROOT/'reports'/'local-evidence-intervention';S=Path(os.environ.get('LEI01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingLocalEvidenceIntervention01'))
sys.path.insert(0,str(ROOT/'contrast_transfer'));import predict as prev
from predict import picture_list,read,SETS,sha,put,WEIGHTS,fixed
from intervene import indices,masks,erase,np,cv2
os.environ['YOLO_CONFIG_DIR']=str(S/'ultralytics')
def main():
 import torch,ultralytics
 from ultralytics import YOLO
 torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and torch.__version__=='2.11.0+cu128' and ultralytics.__version__=='8.4.191'
 net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True
 lock=(prev.ST/'seal.json').read_bytes();assert sha(lock)=='9a8d0446ad503078640b7ab5e65ce94b19fc72c39cf4d73db9be77c48dc27aff';old=json.loads(lock)
 code={n:sha((P/n).read_bytes()) for n in ['observe.py','intervene.py','score.py','lei_stats.py']};pack={};calls=0
 @torch.inference_mode()
 def get(im):
    nonlocal calls
    r=net.predict(im,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];assert net.predictor.model.fp16;calls+=1;return r
 for ds in SETS:
    pack[ds]={};rr=picture_list(ds);sel=prev.ids(len(rr))
    for j,i in enumerate(sel):
       if j%3==2:continue
       row=rr[i];_,px,im=read(row);b=(prev.ST/ds/(str(j)+'.json')).read_bytes();assert sha(b)==old['packets'][ds][j];b=json.loads(b);assert b['pixel']==px
       f=S/ds/f'{j}.json'
       if not f.exists():
          z=get(im);box=z.boxes.xyxy.cpu().numpy().astype(float);conf=z.boxes.conf.cpu().numpy().astype(float);legacy=np.asarray(b['box']['O']).reshape(-1,4);assert box.shape==legacy.shape and np.array_equal(box,legacy)
          native=z.masks.data.cpu().numpy().astype(bool) if z.masks is not None else np.empty((0,*im.shape[:2]),bool);assert native.shape==(len(box),*im.shape[:2])
          union=np.any(native,axis=0);targets=[]
          for ix in indices(conf):
             mm=masks(native[ix],union)
             if mm is None:targets.append(dict(ix=ix,skip=True));continue
             t,p,overlap=mm;sides={}
             for name,m in [('T',t),('P',p)]:
                new=erase(im,m);post=get(new);sides[name]=dict(b=post.boxes.xyxy.cpu().numpy().astype(float).tolist(),pixel_changed=int(np.any(new!=im,axis=2).sum()))
             targets.append(dict(ix=ix,skip=False,area=int(t.sum()),sham_other=overlap,**sides))
          put(f,dict(key=row['id'],px=px,code=code,O=box.tolist(),conf=conf.tolist(),t=targets))
       raw=f.read_bytes();v=json.loads(raw);assert v['code']==code and v['px']==px and v['key']==row['id'];pack[ds][j]=sha(raw)
       if (j+2)%24==0:print(ds,j,flush=True)
 put(S/'seal.json',dict(packets=pack,code=code,engine=old['engine'],prior=sha(lock)));print('sealed',sum(map(len,pack.values())),'photos, GPU calls this invocation',calls,flush=True)
if __name__=='__main__':main()
