from pathlib import Path
import os
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingViewportChange20261218/ultralytics'))
from source_io import *
from view import *
import torch,ultralytics
from ultralytics import YOLO
@torch.inference_mode()
def run():
 torch.set_num_threads(1);cv2.setNumThreads(1);cv2.setRNGSeed(2026);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and str(torch.__version__)=='2.11.0+cu128' and ultralytics.__version__=='8.4.191';net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;rows,gp,skip=cohort();hashes={};seen=set()
 with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
    for g,rs in gp.items():
        hashed=[]
        for j,(i,k) in enumerate(rs):
            a,=fetch(f,rows[i]);b,=fetch(f,rows[k]);assert a.shape==b.shape;h,w=a.shape[:2];sa,sb,cw=windows(w,j%2);p=STORE/g/(str(j)+'.json');cells={}
            for idx,im,start in [(i,a,sa),(k,b,sa),(k,b,sb)]:
                tag=(rows[idx]['pixel'],start);file=STORE/'obs'/(tag[0]+'-'+str(start)+'.json');im=np.ascontiguousarray(im[:,start:start+cw]);seen.add(tag)
                if not file.exists():
                    z=net.predict(im,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,nms=False,retina_masks=True)[0];assert net.predictor.model.fp16;put(file,canonical(dict(pixel=tag[0],start=start,boxes=z.boxes.xyxy.cpu().numpy().astype(float).tolist())))
                z=json.loads(file.read_bytes());assert z['pixel']==tag[0] and z['start']==start;cells[(idx,start)]=z['boxes']
            cmp={};b1=np.ascontiguousarray(b[:,sb:sb+cw]);
            for t,idx,img in [('S',k,b),('N',i,a)]:
                a0=np.ascontiguousarray(img[:,sa:sa+cw]);cmp[t]=dict(a=cells[idx,sa],b=cells[k,sb],dx=estimate(a0,b1),left=rows[idx]['pixel'],right=rows[k]['pixel'])
            put(p,canonical(dict(s=[sa,sb,cw],wh=[w,h],comp=cmp)));hashed.append(sha(p.read_bytes()))
        hashes[g]=hashed;print(g,len(rs),flush=True)
 put(STORE/'seal.json',canonical(dict(hash=hashes,skip=skip,unique=len(seen),engine=[str(torch.__version__),ultralytics.__version__,torch.cuda.get_device_name(),WEIGHTS['Y'][1]],code={n:sha((P/n).read_bytes()) for n in ('source_io.py','view.py','observe.py','PROTOCOL_ko.md')})))
if __name__=='__main__':run()

