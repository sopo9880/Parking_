from pathlib import Path
import os,sys,json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent
ST=Path(os.environ.get('CTR01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingContrastTransfer20261218'));OUT=ROOT/'reports/contrast-transfer'
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(ST/'ultralytics'))
sys.path.insert(0,str(ROOT/'vehicle_masks'))
from bridge import SETS,picture_list,read
from data import fixed,WEIGHTS
from photometry import arms,brightness,cv2,np
def sha(x):return hashlib.sha256(x).hexdigest()
def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_bytes((json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n').encode());os.replace(tmp,path)
def ids(n,count=96):return [(2*j+1)*n//(2*count) for j in range(count)]
def main():
 import torch,ultralytics
 from ultralytics import YOLO
 cv2.setNumThreads(1);torch.set_num_threads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False
 assert torch.cuda.is_available() and torch.__version__=='2.11.0+cu128' and ultralytics.__version__=='8.4.191'
 net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True; code={n:sha((P/n).read_bytes()) for n in ('PROTOCOL_ko.md','predict.py','photometry.py')}; seen=set();hs={}
 for ds in SETS:
    rr=picture_list(ds);hs[ds]=[]
    for j,i in enumerate(ids(len(rr))):
        row=rr[i];checksum,pixel,im=read(row);assert pixel not in seen;seen.add(pixel);f=ST/ds/(str(j)+'.json')
        if not f.exists():
            z={}
            with torch.inference_mode():
                for m,v in arms(im).items():
                    res=net.predict(v,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];assert net.predictor.model.fp16;z[m]=res.boxes.xyxy.cpu().numpy().astype(float).tolist()
            put(f,dict(box=z,b=brightness(im),pixel=pixel,key=row['id'],date=row['date'],code=code))
        raw=f.read_bytes();v=json.loads(raw);assert v['code']==code and v['pixel']==pixel and v['key']==row['id'] and set(v['box'])==set('ORCG')
        hs[ds].append(sha(raw))
        if (j+1)%24==0:print(ds,j+1,flush=True)
 assert len(seen)==192;put(ST/'seal.json',dict(packets=hs,code=code,engine=[str(torch.__version__),ultralytics.__version__,torch.cuda.get_device_name(),WEIGHTS['Y'][1]]))
if __name__=='__main__':main()
