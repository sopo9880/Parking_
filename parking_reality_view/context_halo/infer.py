"""Public pixels only. No annotation or candidate results exposed to detector."""
import os
from pathlib import Path
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingContextHalo20261218/ultralytics'))
import numpy as np,cv2,torch,ultralytics
from time import perf_counter
from context_io import *
from halo import crops,owns,paired
from data import WEIGHTS,fixed,fetch,pack,save,RAW
from ultralytics import YOLO
@torch.inference_mode()
def predict(net,frame,k):
    torch.cuda.synchronize();t0=perf_counter();h,w=frame.shape[:2];boxes=[];masks=[]
    for core,small,wide in crops(w,h):
        l,t,r,b=wide;f=paired(frame,small,wide,k)
        pred=net.predict(f,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0]
        assert net.predictor.model.fp16 and net.predictor.model.end2end
        bs=pred.boxes.xyxy.cpu().numpy().astype(float)
        if not len(bs):continue
        assert tuple(pred.masks.data.shape)==(len(bs),b-t,r-l)
        for j,box in enumerate(bs):
            q=box+np.array([l,t,l,t])
            if owns(core,q):boxes.append(q.tolist());masks.append(pack(pred.masks.data[j].byte().cpu().numpy(),(l,t)))
    torch.cuda.synchronize();return {'boxes':boxes,'masks':masks},(perf_counter()-t0)*1000
def run():
    cv2.setNumThreads(1);torch.manual_seed(0);torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    m=YOLO(str(fixed(*WEIGHTS['Y'])));assert m.model.yaml.get('end2end') is True;m.model.end2end=True
    assert [m.names[i] for i in (2,3,5,7)]==['car','motorcycle','bus','truck']
    rows=inventory();s=[(i,r) for i,r in enumerate(rows) if keep(r)]
    print('RUN',len(s),torch.cuda.get_device_name(),flush=True)
    put(STORE/'engine.json',canonical({'GPU':torch.cuda.get_device_name(),'torch':torch.__version__,'ultralytics':ultralytics.__version__,'weight':WEIGHTS['Y'][1]}))
    predict(m,np.zeros((1208,2400,3),np.uint8),'W')
    with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
        for n,(i,r) in enumerate(s,1):
            if packet(i).exists() and timing(i).exists():continue
            frame,=fetch(f,r);arm={};ms={}
            for k in ('WC' if int(r['pixel'][-1],16)%2 else 'CW'):arm[k],ms[k]=predict(m,frame,k)
            save(packet(i),{'pixel':r['pixel'],'i':i,'arms':arm})
            if not timing(i).exists():save(timing(i),ms)
            if n%20==0:print('images',n,'/',len(s),flush=True)
    proof=seal(rows);put(STORE/'seal.json',canonical(proof));print('SEALED',proof,flush=True)
if __name__=='__main__':run()

