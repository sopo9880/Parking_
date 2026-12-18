from vcl_io import *
from vcl import moments
def main():
 D.mkdir(exist_ok=True);os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(D/'settings'));check(IMG);assert sha(YWEIGHT)==PIN
 import cv2,torch
 from ultralytics import YOLO
 assert torch.cuda.is_available();cv2.setNumThreads(1);model=YOLO(str(YWEIGHT));assert model.model.yaml.get('end2end') is True;model.model.end2end=True;allc={};new=0
 with zipfile.ZipFile(IMG) as z:
  for c in range(6):
   f=D/f'cam-{c}.json'
   if not f.exists():
    ops=[]
    for i in range(1,243):
     im=image(z,c,i);r=model.predict(im,imgsz=640,conf=.25,iou=.60,classes=[2,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];assert model.predictor.model.fp16 and model.predictor.model.end2end;new+=1;rows=[]
     for j,b in enumerate(r.boxes.data.cpu().numpy()):
      m=r.masks.data[j].cpu().numpy()>0;assert m.shape==im.shape[:2];rows.append([int(b[5]),list(map(float,b[:4])),moments(m)])
     ops.append(rows)
    assert len(ops)==242;dump(f,ops)
   allc[c]=sha(f);print('sealed',c,flush=True)
 f=D/'sealed.json';dump(f,allc);(D/'seal.txt').write_text(sha(f),encoding='ascii');print('seal',sha(f),'new',new)
if __name__=='__main__':main()

