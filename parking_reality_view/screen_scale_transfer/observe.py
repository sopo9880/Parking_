from pathlib import Path
import sys,os,json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent
ST=Path(os.environ.get('SST01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingScreenScaleTransfer20261218'));OUT=ROOT/'reports/screen-scale-transfer'
os.environ.update(YOLO_CONFIG_DIR=str(ST/'ultralytics'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false')
sys.path.insert(0,str(ROOT/'vehicle_masks'))
from data import LAB,source,fetch,WEIGHTS,fixed,load,cv2,np
from registry import packets,open_packet
A='OHKLD'
def sha(b):return hashlib.sha256(b).hexdigest()
def put(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);f=p.with_suffix('.tmp');f.write_bytes((json.dumps(v,sort_keys=True,separators=(',',':'))+'\n').encode());os.replace(f,p)
def sample(rows):
 g=[x for x in rows if x['tick'] is not None];assert sorted(x['tick'] for x in g)==list(range(0,12301,100)) and max(abs(x['tick']/10-x['pts']) for x in g)<.05
 use=[i for i,r in enumerate(rows) if r['review_key'] or (r['tick'] is not None and r['tick']>=3000)];assert len(use)==136 and sum(r['review_key'] for r in rows)==42;return use
def main():
 import torch,ultralytics
 from ultralytics import YOLO
 from data import code,RAW
 b,rows=source('site');use=sample(rows);prior=load(LAB/'lock.json')['site'];plan=load(LAB/'plan.json');assert prior['plan']==sha((LAB/'plan.json').read_bytes()) and plan['code']==code() and plan['models']=={k:v[1] for k,v in WEIGHTS.items()} and plan['raw']['site']==list(RAW['site'])
 h=hashlib.sha256();n=0
 for _,_,_,fp in packets(rows,'site'):h.update(bytes.fromhex(sha(fp.read_bytes())));n+=1
 assert n==prior['n']==498 and h.hexdigest()==prior['rows'];sig={n:sha((P/n).read_bytes()) for n in ('PROTOCOL_ko.md','observe.py')}
 torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and torch.__version__=='2.11.0+cu128' and ultralytics.__version__=='8.4.191'
 net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True
 @torch.inference_mode()
 def det(im,size):
    z=net.predict(im,imgsz=size,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];assert net.predictor.model.fp16;return z.boxes.xyxy.cpu().numpy().astype(float).tolist()
 hs=[]
 with b.open('rb') as f:
    for nr,i in enumerate(use):
        r=rows[i];fp=ST/'predictions'/(str(i)+'.json')
        if not fp.exists():
            arr={a:[] for a in A}
            for j,im in enumerate(fetch(f,r)):
                q=open_packet(i,j,r,LAB/'site'/f'{i:04d}-{j}.json');assert im.shape==(486,864,3)
                small=cv2.resize(im,(432,243),interpolation=cv2.INTER_AREA);low=cv2.resize(small,(864,486),interpolation=cv2.INTER_LINEAR)
                z=dict(O=q['boxes']['Y'],K=q['boxes']['H'],H=det(im,1344),D=det(low,1344),L=det(low,960))
                for a,v in z.items():arr[a].append(v if r['review_key'] else len(v))
            put(fp,dict(code=sig,pix=r['pixel'],counts=arr,review=r['review_key'],i=i))
        raw=fp.read_bytes();x=json.loads(raw);assert x['code']==sig and x['pix']==r['pixel'] and x['i']==i and x['review']==r['review_key'];hs.append(sha(raw))
        if (nr+1)%30==0:print('anonymous frame batches done',nr+1,flush=True)
 put(ST/'seal.json',dict(records=hs,code=sig,prior=prior['rows'],engine=[str(torch.__version__),ultralytics.__version__,torch.cuda.get_device_name()]));print('sealed:',len(hs),'local-only records',flush=True)
if __name__=='__main__':main()
