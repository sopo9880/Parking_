from pathlib import Path
import os
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingRegionalFocus20261218/ultralytics'))
from localio import *
from focus import *
import torch,ultralytics
from ultralytics import YOLO
@torch.inference_mode()
def run():
 torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and str(torch.__version__)=='2.11.0+cu128' and ultralytics.__version__=='8.4.191';net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;rows,groups=cohorts();seal={}
 with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
    for g,(tr,te,_) in groups.items():
        ref=np.median([features(next(fetch(f,rows[i]))) for i in tr],axis=0);assert (ref>0).all();seal[g]=[]
        for j,i in enumerate(te):
            path=loc(g,i);r=rows[i];side=j%2
            if not path.exists():
                im,=fetch(f,r);res={}
                for a,x in altered(im,side).items():
                    val=features(x);out=net.predict(x,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];assert net.predictor.model.fp16;res[a]=dict(v=val.tolist(),alerts=alarms(val,ref),box=out.boxes.xyxy.cpu().numpy().astype(float).tolist())
                put(path,canonical(dict(pixel=r['pixel'],side=side,base=ref.tolist(),condition=res)))
            rec=json.loads(path.read_bytes());assert rec['pixel']==r['pixel'] and rec['side']==side and len(rec['condition'])==3;seal[g].append(digest(path.read_bytes()))
        print('frozen',g,len(te),flush=True)
 put(STORE/'seal.json',canonical(dict(packets=seal,engine=[str(torch.__version__),ultralytics.__version__,torch.cuda.get_device_name(),WEIGHTS['Y'][1]],code={n:digest((P/n).read_bytes()) for n in ('focus.py','observe.py','localio.py','PROTOCOL_ko.md')})))
if __name__=='__main__':run()

