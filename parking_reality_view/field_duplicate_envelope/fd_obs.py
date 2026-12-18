from pathlib import Path
import os,sys,hashlib,json
P=Path(__file__).resolve().parent;ROOT=P.parent;OUT=ROOT/'reports'/'field-duplicate-envelope';ST=Path(os.environ.get('FDE01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingFieldDuplicateEnvelope01'))
sys.path.insert(0,str(ROOT/'screen_scale_transfer'));import observe as sst
from observe import source,fetch,sha,put,LAB,WEIGHTS,fixed,np,cv2,sample,packets,open_packet
from data import canvas,code as vm_code,RAW
sys.path.insert(0,str(ROOT/'mask_duplicate_guard'));from mdg import decide
os.environ['YOLO_CONFIG_DIR']=str(ST/'ultralytics')
def code():return {n:sha((P/n).read_bytes()) for n in ('fd_obs.py','score.py','fde_stats.py')}
def main():
 import torch,ultralytics
 from ultralytics import YOLO
 b,rr=source('site');use=sample(rr);lock=json.loads((LAB/'lock.json').read_bytes())['site'];plan=json.loads((LAB/'plan.json').read_bytes());assert lock['plan']==sha((LAB/'plan.json').read_bytes()) and plan['code']==vm_code() and plan['raw']['site']==list(RAW['site'])
 h=hashlib.sha256();n=0
 for _,_,_,f in packets(rr,'site'):h.update(bytes.fromhex(sha(f.read_bytes())));n+=1
 assert h.hexdigest()==lock['rows'] and n==lock['n']==498
 sc=code();guard=sha((ROOT/'mask_duplicate_guard'/'mdg.py').read_bytes());pub=json.loads((ROOT/'reports'/'mask-duplicate-guard'/'seal.json').read_bytes());assert guard==pub['code']['mdg.py']
 torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and torch.__version__=='2.11.0+cu128' and ultralytics.__version__=='8.4.191'
 net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;files=[];copies=checks=0
 with b.open('rb')as fi,torch.inference_mode():
    for j,i in enumerate(use):
       r=rr[i];f=ST/'private'/f'{i}.json'
       if not f.exists():
          arms={a:[]for a in 'OBMQ'};nm=nc=0
          for part,im in enumerate(fetch(fi,r)):
             old=open_packet(i,part,r,LAB/'site'/f'{i:04d}-{part}.json');model=net.predict(im,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0]
             assert net.predictor.model.fp16;box=model.boxes.xyxy.cpu().numpy().astype(float);m=model.masks.data.cpu().numpy().astype(bool) if model.masks is not None else np.empty((0,*im.shape[:2]),bool)
             assert np.array_equal(box,np.array(old['boxes']['Y']).reshape(-1,4)) and m.shape==(len(box),*im.shape[:2]) and all(np.array_equal(m0,canvas(it,im.shape[:2]))for m0,it in zip(m,old['masks']['Y'],strict=True))
             keep,_,cc=decide(box,m,model.boxes.conf.cpu().numpy().astype(float));nm+=len(box);nc+=cc
             for a in arms:arms[a].append(box[keep[a]].tolist() if r['review_key'] else len(keep[a]))
          put(f,dict(px=r['pixel'],k=i,arms=arms,nm=nm,nc=nc,code=sc,guard=guard))
       raw=f.read_bytes();v=json.loads(raw);assert v['px']==r['pixel']and v['k']==i and v['code']==sc and v['guard']==guard;files.append(sha(raw));copies+=v['nm'];checks+=v['nc']
       if(j+1)%32==0:print('processed anonymous groups',j+1,flush=True)
 seal=dict(code=sc,guard=guard,records=files,copies=copies,checks=checks,engine=pub['engine']);put(ST/'seal.json',seal)
 put(OUT/'seal.json',dict(code=sc,guard=guard,anonymous_groups=len(files),panels=3*len(files),copies=copies,checks=checks,seal=sha((ST/'seal.json').read_bytes())));print('field decisions sealed',len(files),copies,flush=True)
if __name__=='__main__':main()
