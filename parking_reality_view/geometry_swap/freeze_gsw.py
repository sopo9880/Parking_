from gs_io import *
from swap import *
def main():
 import cv2
 C.mkdir(exist_ok=True);os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(C/'settings'));check(IMG);check(DET);assert sha(YWEIGHT)==PIN
 from ultralytics import YOLO
 import torch
 assert torch.cuda.is_available();cv2.setNumThreads(1);model=YOLO(str(YWEIGHT));assert model.model.yaml.get('end2end') is True;model.model.end2end=True;old=json.loads(DET.read_bytes());allc={};new=0
 with zipfile.ZipFile(IMG) as z:
  for c in range(6):
   dest=C/f'cam-{c}.json'
   if not dest.exists():
    ps=[]
    for j in range(121):
     im=image(z,c,122+j);r=model.predict(im,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0]
     assert model.predictor.model.fp16 and model.predictor.model.end2end;new+=1;yy=[];mm=[];fallback=0
     for i,b in enumerate(r.boxes.data.cpu().numpy()):
      if int(b[5])!=2:continue
      bb=list(map(float,b[:4]));mask=r.masks.data[i].cpu().numpy()>0;assert mask.shape==im.shape[:2];mb,empty=envelope(mask,bb);fallback+=int(empty);yy.append(bb);mm.append(mb)
     o=asbox(old[f'{c}:{j}:-1']);_,ix=alternatives(o,yy,mm);ps.append(dict(y=yy,m=mm,join=list(map(list,sorted(ix.items()))),fallback=fallback))
    dump(dest,ps)
   allc[c]=sha(dest);print('sealed cam',c,flush=True)
 f=C/'sealed.json';dump(f,allc);(C/'seal.txt').write_text(sha(f),encoding='ascii');print('sealed',sha(f),'new',new,flush=True)
if __name__=='__main__':main()
