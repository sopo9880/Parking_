from pathlib import Path
import os
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingLowlightDetection20261218/ultralytics'))
from ll_io import *
from light import conditions,cv2
import torch,ultralytics
from ultralytics import YOLO
@torch.inference_mode()
def main():
 torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and str(torch.__version__)=='2.11.0+cu128' and ultralytics.__version__=='8.4.191';net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;rows,gp=cohort();s={}
 with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
    for g,ii in gp.items():
        s[g]=[]
        for i in ii:
            r=rows[i];file=STORE/g/(str(i)+'.json')
            if not file.exists():
                im,=fetch(f,r);v,gate=conditions(im);outputs={}
                for arm,image in v.items():
                    z=net.predict(image,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];assert net.predictor.model.fp16;outputs[arm]=z.boxes.xyxy.cpu().numpy().astype(float).tolist()
                put(file,canonical(dict(pixel=r['pixel'],outputs=outputs,gate=gate)))
            blob=file.read_bytes();q=json.loads(blob);assert q['pixel']==r['pixel'] and len(q['outputs'])==4;s[g].append(sha(blob))
        print('frozen',g,len(ii),'pictures',flush=True)
 put(STORE/'seal.json',canonical(dict(records=s,engine=[str(torch.__version__),ultralytics.__version__,torch.cuda.get_device_name(),WEIGHTS['Y'][1]],code={n:sha((P/n).read_bytes()) for n in ('PROTOCOL_ko.md','ll_io.py','light.py','observe.py')})))
if __name__=='__main__':main()

