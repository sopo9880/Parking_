import os
from pathlib import Path
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingZoomRoute20261218/ultralytics'))
from zr_io import *
import cv2,torch,ultralytics
from ultralytics import YOLO
from time import perf_counter
@torch.inference_mode()
def main():
 cv2.setNumThreads(1);torch.set_num_threads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and str(torch.__version__)=='2.11.0+cu128' and ultralytics.__version__=='8.4.191'
 rows,br,gr=split();old=read(OLD/'seal.json');assert seal(gr)==old['predictions'];handles=[r for g in extra.SETS for r in extra.picture_list(g)];net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;checks={}
 with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as fh:
    for g,arr in gr.items():
        checks[g]=[]
        for j,r in enumerate(arr):
            dest=path(g,j);pk=read(packet(g,j));hb=getH(r);sh=pk['shape'];route=routes(hb,pk['M'],sh,j);offs={k:[int(round(x*8)),int(round(y*8))] for k,(x,y) in route.items()}
            if not dest.exists():
                if r[3]:
                    ck,px,im=extra.read(handles[r[1]]);assert ck==br[r[1]]['sha'] and px==r[0]
                else:im,=fetch(fh,rows[r[1]])
                assert tuple(sh)==im.shape[:2];unique={}
                for key,(x,y) in route.items():
                    code=str(offs[key]);core,crop=geom(x,y,*sh)
                    if code in unique:continue
                    a,b,u,v=crop;pic=np.ascontiguousarray(im[b:v,a:u]);torch.cuda.synchronize();st=perf_counter();z=net.predict(pic,imgsz=960,conf=.25,iou=.6,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];cr=z.boxes.xyxy.cpu().numpy().astype(float);torch.cuda.synchronize();ms=(perf_counter()-st)*1000
                    assert net.predictor.model.fp16 and net.model.end2end
                    out=screened(undo(cr,core,crop,False),hb);unique[code]=dict(boxes=out.tolist(),ms=ms)
                put(dest,canonical(dict(pixel=r[0],off=offs,records=unique)))
            rr=read(dest);assert rr['pixel']==r[0] and rr['off']==offs;checks[g].append(sha(dest.read_bytes()))
        print('sealed',g,len(arr),flush=True)
 put(STORE/'seal.json',canonical(dict(checks=checks,prior=old['predictions'],code={q:sha((P/q).read_bytes()) for q in ('PROTOCOL_ko.md','route_math.py','zr_io.py','observe.py')},torch=str(torch.__version__),yolo=ultralytics.__version__,weights=WEIGHTS['Y'][1],gpu=torch.cuda.get_device_name())))
if __name__=='__main__':main()

