"""Image-only GPU inference; no reference annotations or comparison scores are opened."""
import os
from pathlib import Path
base=Path(os.environ['LOCALAPPDATA'])/'ParkingNativeResolution20261218'
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(base/'ultralytics'))
import numpy as np,cv2,torch,ultralytics,sys
from time import perf_counter
from inputs import *
from core import tiles,owns,lowpass
from data import WEIGHTS,fixed,fetch,pack,save,RAW
from ultralytics import YOLO
@torch.inference_mode()
def arm(net,frame,k):
    torch.cuda.synchronize();start=perf_counter()
    v=lowpass(frame) if k=='L' else frame
    h,w=v.shape[:2]; boxes=[];masks=[]
    for core,(l,t,r,b) in tiles(w,h):
        f=np.ascontiguousarray(v[t:b,l:r])
        ret=net.predict(f,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0]
        assert net.predictor.model.end2end and net.predictor.model.fp16
        bs=ret.boxes.xyxy.cpu().numpy().astype(float)
        if not len(bs):continue
        assert tuple(ret.masks.data.shape)==(len(bs),b-t,r-l)
        for i,box in enumerate(bs):
            q=box+np.array([l,t,l,t]);x,y=(q[:2]+q[2:])/2
            if owns(core,x,y):
                boxes.append(q.tolist());masks.append(pack(ret.masks.data[i].byte().cpu().numpy(),(l,t)))
    torch.cuda.synchronize()
    return dict(boxes=boxes,masks=masks),(perf_counter()-start)*1000
def run():
    cv2.setNumThreads(1);torch.manual_seed(0);torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    net=YOLO(str(fixed(*WEIGHTS['Y'])));assert net.model.yaml.get('end2end') is True
    net.model.end2end=True
    assert [net.names[i] for i in (2,3,5,7)]==['car','motorcycle','bus','truck']
    rows=inventory();s=selected(rows);assert sum(r['source']=='ndis' for _,r in s)==142
    print('RUN',len(s),torch.cuda.get_device_name(),torch.__version__,ultralytics.__version__,flush=True)
    put(STORE/'engine.json',canonical(dict(torch=torch.__version__,ultralytics=ultralytics.__version__,gpu=torch.cuda.get_device_name(),weights=WEIGHTS['Y'][1],opencv=cv2.__version__)))
    arm(net,np.zeros((1208,2400,3),np.uint8),'N')
    with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
        for n,(i,r) in enumerate(s,1):
            if packet(i).exists() and timing(i).exists():continue
            im,=fetch(f,r);arms={};times={}
            for k in ('NL' if int(r['pixel'][-1],16)%2 else 'LN'):
                arms[k],times[k]=arm(net,im,k)
            save(packet(i),dict(i=i,pixel=r['pixel'],arms=arms))
            if not timing(i).exists():save(timing(i),times)
            if n%10==0:print('processed',n,'/',len(s),flush=True)
    seal=make_seal(rows);put(STORE/'seal.json',canonical(seal));print('SEALED',seal,flush=True)
if __name__=='__main__':run()

