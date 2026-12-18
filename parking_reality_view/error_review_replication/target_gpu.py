from err_common import *
import cv2,numpy as np
from data import WEIGHTS,source,fixed,fetch
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(S/'ultralytics'))
def main():
 import torch,ultralytics
 from ultralytics import YOLO
 fit=json.loads((S/'fit.json').read_bytes());assert fit['code']==code();rows,g=subset();src=set(json.loads((S/'sources.json').read_bytes()));assert not src.intersection(rows[i]['pixel'] for ids in g.values() for i in ids)
 binary,rr=source('public');assert rows==rr;cv2.setNumThreads(1);torch.set_num_threads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and torch.__version__=='2.11.0+cu128' and ultralytics.__version__=='8.4.191';net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;rec={}
 with binary.open('rb') as fi,torch.inference_mode():
    for k,ids in g.items():
       for i in ids:
          row=rows[i];im,=fetch(fi,row);f=S/'public'/f'{i}.json';v=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());assert row['pixel']==v['pixel'];old=np.array(v['out']['boxes']['Y'],float).reshape(-1,4)
          if not f.exists():
             res=net.predict(im,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];assert net.predictor.model.fp16;box=res.boxes.xyxy.cpu().numpy().astype(float);conf=res.boxes.conf.cpu().numpy().astype(float)
             assert np.array_equal(box,old),(k,i,'VM01 source boxes differ',len(old),len(box))
             put(f,canonical(dict(px=row['pixel'],box=box.tolist(),conf=conf.tolist(),code=code())))
          raw=f.read_bytes();z=json.loads(raw);assert z['px']==row['pixel'] and z['code']==code() and np.array_equal(np.array(z['box']).reshape(-1,4),old);rec[str(i)]=sha(raw)
       print('validated public group',k,flush=True)
 put(S/'gpu.json',canonical(dict(records=rec,source=sha((S/'fit.json').read_bytes()),engine=[torch.__version__,ultralytics.__version__,WEIGHTS['Y'][1]])))
if __name__=='__main__':main()
