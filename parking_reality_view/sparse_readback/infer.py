"""RBK01: detector forward once; compare native-output methods on exactly those captured tensors."""
import os
from pathlib import Path
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingSparseReadback20261218/ultralytics'))
import cv2,numpy as np,torch,ultralytics
from ultralytics.models.yolo.segment.predict import SegmentationPredictor
from ultralytics.engine.results import Results
from ultralytics import YOLO
from ultralytics.utils import ops
from time import perf_counter
from rb_data import *
from data import fixed,WEIGHTS,RAW,fetch,pack,save
from readback_core import roi,slices,modes
class Capture(SegmentationPredictor):
    def construct_result(self,pred,img,orig_img,img_path,proto):
        # Boxes and coefficients already went through the installed detector's class filter.
        boxes=ops.scale_boxes(img.shape[2:],pred[:,:4].clone(),orig_img.shape);self.raw=(proto,pred[:,6:],boxes)
        return Results(orig_img,path=img_path,names=self.model.names,boxes=torch.cat((boxes,pred[:,4:6]),dim=1))
def decode(raw,bxs,hw,k):
    proto,cf,boxes=raw;h,w=hw;n=len(bxs);a=[];transfer=0
    groups=slices(n,4 if k=='G' else max(n,1))
    for l,r in groups:
        masks=ops.process_mask_native(proto,cf[l:r],boxes[l:r],hw)
        assert masks.dtype==torch.uint8 and tuple(masks.shape)==(r-l,h,w)
        if k=='F':
            v=masks.cpu().numpy();transfer+=v.nbytes
            for m in v:a.append(pack(m))
            del v
        else:
            for j in range(r-l):
                x,y,u,b=roi(bxs[l+j],hw)
                # Contiguous slice guarantees only the ROI payload is copied to the host.
                m=masks[j,y:b,x:u].contiguous().cpu().numpy();transfer+=m.nbytes
                a.append(pack(m,(x,y)) if m.size else [0,0,0,0,''])
        del masks
    return a,transfer
@torch.inference_mode()
def main():
    torch.manual_seed(0);torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;cv2.setNumThreads(1)
    model=YOLO(str(fixed(*WEIGHTS['Y'])));assert model.model.yaml.get('end2end') is True;model.model.end2end=True
    assert [model.names[i] for i in (2,3,5,7)]==['car','motorcycle','bus','truck']
    def forward(f):
        model.predict(f,predictor=Capture,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)
        m=model.predictor;assert isinstance(m,Capture) and m.model.fp16 and m.model.end2end;raw=m.raw;m.raw=None;m.results=None;return raw
    warm=np.zeros((750,1000,3),np.uint8);forward(warm)
    proto=torch.randn((32,48,64),device='cuda');cf=torch.randn((12,32),device='cuda');bx=torch.rand((12,4),device='cuda');bx[:,:2]*=100;bx[:,2:]=bx[:,:2]+98
    for k in 'FRG':decode((proto,cf,bx),bx.cpu().tolist(),(240,320),k)
    del proto,cf,bx
    rows=inventory();ids=selected(rows);print('RUN',len(ids),torch.cuda.get_device_name(),flush=True)
    put(STORE/'env.json',canonical(dict(torch=torch.__version__,ultralytics=ultralytics.__version__,gpu=torch.cuda.get_device_name(),weights=WEIGHTS['Y'][1])))
    with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as fp:
        for seq,i in enumerate(ids):
            if packet(i).exists() and tim(i).exists():continue
            r=rows[i];f,=fetch(fp,r);hw=f.shape[:2];raw=forward(f);box=raw[2].cpu().tolist();arms={};ts=[]
            for rep in range(3):
                row={}
                for k in modes(seq,rep):
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();cur=torch.cuda.memory_allocated();start=perf_counter()
                    v,size=decode(raw,box,hw,k);torch.cuda.synchronize();dt=(perf_counter()-start)*1000;peak=torch.cuda.max_memory_allocated()
                    if rep==0:arms[k]=v
                    else:assert v==arms[k]
                    row[k]={'ms':dt,'peak':peak,'extra':peak-cur,'bytes':size}
                ts.append(row)
            del raw;save(packet(i),{'i':i,'pixel':r['pixel'],'boxes':box,'arms':arms});save(tim(i),ts)
            if (seq+1)%15==0:print('photos',seq+1,flush=True)
    s=seal(rows);put(STORE/'seal.json',canonical(s));print('SEALED',s,flush=True)
if __name__=='__main__':main()

