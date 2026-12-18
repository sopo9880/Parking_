from pathlib import Path
import os
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingCommonCrop20261218/ultralytics'))
from cv_io import *
from cv_math import *
import torch,ultralytics,cv2
from ultralytics import YOLO
@torch.inference_mode()
def run():
 torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and str(torch.__version__)=='2.11.0+cu128' and ultralytics.__version__=='8.4.191';net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;rows,gp,skips,ban=split();hashes={};seen=set()
 with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
    for g,rs in gp.items():
        hashes[g]=[]
        for j,pp in enumerate(rs):
            base=[];s=j%2
            for who,idx in enumerate(pp):
                im,=fetch(f,rows[idx]);h,w=im.shape[:2];o={}
                for arm in 'KCP':
                    for side in ((s,1-s) if who and arm=='K' else ((s,) if arm!='K' or not who else (1-s,))):
                        key=arm+str(side) if arm=='K' else arm;x,offset=frame(im,arm,side);sig=sha(x.tobytes()+np.asarray(x.shape,'<i4').tobytes());dest=STORE/'cache'/(sig+'.json');seen.add(sig)
                        if not dest.exists():
                            pr=net.predict(x,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];assert net.predictor.model.fp16;put(dest,canonical(dict(pixel=sig,boxes=pr.boxes.xyxy.cpu().numpy().astype(float).tolist())))
                        z=json.loads(dest.read_bytes());assert z['pixel']==sig;o[key]=globalize(z['boxes'],offset).tolist()
                base.append(dict(pixel=rows[idx]['pixel'],obs=o))
            p=STORE/g/(str(j)+'.json');put(p,canonical(dict(wh=[w,h],side=s,frames=base)));hashes[g].append(sha(p.read_bytes()))
        print('frozen',g,len(rs),flush=True)
 put(STORE/'seal.json',canonical(dict(packets=hashes,skips=skips,previous_pixels=ban,unique=len(seen),engine=[str(torch.__version__),ultralytics.__version__,torch.cuda.get_device_name(),WEIGHTS['Y'][1]],code={n:sha((P/n).read_bytes()) for n in ('cv_math.py','cv_io.py','observe.py','PROTOCOL_ko.md')})))
if __name__=='__main__':run()

