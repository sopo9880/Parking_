from pathlib import Path
import os
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingZoomCorroboration20261218/ultralytics'))
from hc_io import *
import cv2,torch,ultralytics
from ultralytics import YOLO
@torch.inference_mode()
def main():
 cv2.setNumThreads(1);torch.set_num_threads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and str(torch.__version__)=='2.11.0+cu128' and ultralytics.__version__=='8.4.191';rows,br,z,tr,gs=cohort();source=read(ZOLD/'seal.json');assert seal(z)==source['predictions'];bank=route_bank(z,tr);nets={k:YOLO(str(fixed(*WEIGHTS[k]))) for k in 'YV'};nets['Y'].model.end2end=True;assert not getattr(nets['V'].model,'end2end',False);checks={};handles=[r for h in extra.SETS for r in extra.picture_list(h)]
 with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
    for g,rs in gs.items():
        checks[g]=[]
        for j,r in enumerate(rs):
            w=path(g,j)
            if not w.exists():
                if r[3]:
                    ck,px,im=extra.read(handles[r[1]]);assert ck==br[r[1]]['sha'] and px==r[0]
                else:im,=fetch(f,rows[r[1]])
                h=getH(r);core,crop=cores(im.shape[:2])[bank[g]];x,y,u,v=crop;pic=np.ascontiguousarray(im[y:v,x:u]);bs={};score={}
                for k,net in nets.items():
                    kwargs=dict(nms=False) if k=='Y' else {};z0=net.predict(pic,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,**kwargs)[0];assert net.predictor.model.fp16
                    raw=z0.boxes.xyxy.cpu().numpy().astype(float);sc=z0.boxes.conf.cpu().numpy().astype(float);bs[k],score[k]=clean(raw,sc,core,crop,h);assert np.array_equal(bs[k],screened(undo(raw,core,crop,False),h))
                ix=selections(bs['Y'],score['Y'],bs['V']);out={k:bs['Y'][indices].tolist() for k,indices in ix.items()};out['V']=bs['V'].tolist()
                put(w,canonical(dict(pixel=r[0],shape=list(im.shape[:2]),pred=out,common=len(set(ix['B'])&set(ix['Q'])))))
            a=read(w);assert a['pixel']==r[0] and len(a['pred']['B'])==len(a['pred']['Q']);checks[g].append(sha(w.read_bytes()))
        print('sealed',g,len(rs),flush=True)
 put(STORE/'seal.json',canonical(dict(checks=checks,prior=source['predictions'],code={n:sha((P/n).read_bytes()) for n in ('PROTOCOL_ko.md','cor_math.py','hc_io.py','observe.py')},engine=[str(torch.__version__),ultralytics.__version__,WEIGHTS['Y'][1],WEIGHTS['V'][1],torch.cuda.get_device_name()])))
if __name__=='__main__':main()

