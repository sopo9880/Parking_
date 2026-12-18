"""One fresh local process. All raw box coordinates stay in RAM; only private signatures persist."""
import sys,time,os,json,hashlib
from pathlib import Path
clock=time.perf_counter_ns
start,block,arm=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3];entry=clock();s=Path(os.environ['LOCALAPPDATA'])/'ParkingWarmShapes20261218'
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(s/'ultralytics'),YOLO_VERBOSE='false')
import cv2,torch,ultralytics,numpy as np
from ultralytics import YOLO
imports=clock();cv2.setNumThreads(1);torch.set_num_threads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False
assert torch.cuda.is_available() and str(torch.__version__)=='2.11.0+cu128' and ultralytics.__version__=='8.4.191'
ims=[np.load(s/f'{i}.npy',allow_pickle=False) for i in range(6)];ww=[np.full_like(ims[i],127) for i in (1,0)];net=YOLO((s/'weights.txt').read_text('utf8'));net.model.end2end=True;torch.cuda.synchronize();ready=clock()
@torch.inference_mode()
def action(pic):
 t0=clock();out=net.predict(pic,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];box=out.boxes.data.detach().cpu().numpy();torch.cuda.synchronize();t1=clock();assert net.predictor.model.fp16
 vals=sorted(tuple([*np.rint(v[:4].astype(float)*100).astype(int).tolist(),int(round(float(v[4])*10000)),int(v[5])]) for v in box);return [t0,t1],hashlib.sha256(json.dumps(vals,separators=(',',':')).encode()).hexdigest(),len(vals)
pre=[action(im)[0] for im in ww[:{'O':0,'S':1,'D':2}[arm]]];calls=[action(x) for x in ims];finish=clock();obj=dict(block=block,arm=arm,start=start,entry=entry,imports=imports,ready=ready,pre=pre,calls=calls,finish=finish,device=torch.cuda.get_device_name());(s/f'{block}_{arm}.json').write_text(json.dumps(obj),'utf8')

