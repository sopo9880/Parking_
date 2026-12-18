"""Offline three-frame GPU experiment. Image-only inference and timings."""
import os
from pathlib import Path
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingTripleBatch20261218/ultralytics'))
import numpy as np,cv2,torch,ultralytics
from ultralytics import YOLO
from time import perf_counter
from batch_data import *
from batch_core import order
from data import fixed,WEIGHTS,RAW,fetch,pack,save
def call(m,frames,rect):
    return m.predict(frames,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=(len(frames) if isinstance(frames,list) else 1),quantize=16,rect=rect,verbose=False,save=False,retina_masks=True,nms=False)
def extract(ret,shape):
    boxes=ret.boxes.xyxy.cpu().numpy().astype(float);ms=[]
    if len(boxes):
        assert tuple(ret.masks.data.shape)==(len(boxes),*shape)
        for t in ret.masks.data.byte().cpu().numpy():ms.append(pack(t))
    return {'boxes':boxes.tolist(),'masks':ms}
@torch.inference_mode()
def main():
    cv2.setNumThreads(1);torch.manual_seed(0);torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    m=YOLO(str(fixed(*WEIGHTS['Y'])));assert m.model.yaml.get('end2end') is True;m.model.end2end=True
    assert [m.names[i] for i in (2,3,5,7)]==['car','motorcycle','bus','truck']
    rows=inventory();se=select(rows)
    warm=[np.zeros((750,1000,3),np.uint8),np.zeros((1208,2400,3),np.uint8),np.zeros((1808,2400,3),np.uint8)]
    for rect in (True,False):
        for f in warm:call(m,f,rect)
        call(m,warm,rect);call(m,[warm[0]]*3,rect)
    m.predictor.results=None
    assert m.predictor.model.fp16 and m.predictor.model.end2end
    shapes=[]
    def seen(model,args):shapes.append(list(args[0].shape))
    handle=m.predictor.model.register_forward_pre_hook(seen)
    put(STORE/'engine.json',canonical({'torch':torch.__version__,'ultralytics':ultralytics.__version__,'gpu':torch.cuda.get_device_name(),'weights':WEIGHTS['Y'][1]}))
    print('RUN 60 groups * 4 modes * 3 repeats',flush=True)
    with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as fp:
        for i,(s,g,ids) in enumerate(se):
            if packet(i).exists() and timing(i).exists():continue
            f=[next(fetch(fp,rows[j])) for j in ids];a={};logs=[]
            for rep in range(3):
                tt={}
                for k in order(i,rep):
                    shapes.clear();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    b0=torch.cuda.memory_allocated();start=perf_counter()
                    if k in 'SQ':rr=[call(m,im,k=='S')[0] for im in f]
                    else:rr=call(m,f,k=='A')
                    torch.cuda.synchronize();ms=(perf_counter()-start)*1000;pk=torch.cuda.max_memory_allocated()
                    assert [tuple(z.orig_shape) for z in rr]==[im.shape[:2] for im in f]
                    assert len(shapes)==(3 if k in 'SQ' else 1) and all(x[0]==(1 if k in 'SQ' else 3) for x in shapes)
                    if k in 'QB':assert all(x[2:]==[960,960] for x in shapes)
                    tt[k]={'ms':ms,'start_B':b0,'peak_B':pk,'shapes':shapes.copy(),'num':[len(z.boxes) for z in rr]}
                    if rep==0:a[k]=[extract(z,im.shape[:2]) for z,im in zip(rr,f,strict=True)]
                    del rr;m.predictor.results=None
                logs.append(tt)
            save(packet(i),{'pixels':[rows[j]['pixel'] for j in ids],'arms':a});save(timing(i),logs)
            if (i+1)%10==0:print('groups',i+1,flush=True)
    handle.remove();d=seal(rows);put(STORE/'seal.json',canonical(d));print('SEALED',d,flush=True)
if __name__=='__main__':main()

