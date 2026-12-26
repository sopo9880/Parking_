"""Four explicitly verified output modes. Frozen IEO01 ROI copy and observation logic."""
from time import perf_counter as timer
import sys

from lab import ARMS, HW, MODEL, ROOT, fixed, np, vm

sys.path.insert(0,str(ROOT/'sparse_readback'))
from readback_core import roi, slices
import torch
import ultralytics
from ultralytics.models.yolo.segment.predict import SegmentationPredictor
from ultralytics.utils import ops
from ultralytics.engine.results import Results
from ultralytics import YOLO


class Capture(SegmentationPredictor):
    def construct_result(self,pred,img,orig_img,img_path,proto):
        boxes = ops.scale_boxes(img.shape[2:],pred[:,:4].clone(),orig_img.shape)
        self.raw = (proto,pred[:,6:],boxes)
        return Results(orig_img,path=img_path,names=self.model.names,boxes=torch.cat((boxes,pred[:,4:6]),dim=1))


def masks(raw, bounds, hw, check):
    proto, coeff, boxes = raw
    assert len(coeff)==len(boxes)==len(bounds)
    packed=[]
    size=0
    for l,r in slices(len(boxes),4):
        patch = ops.process_mask_native(proto,coeff[l:r],boxes[l:r],hw)
        assert patch.dtype==torch.uint8 and tuple(patch.shape)==(r-l,*hw)
        for j in range(l,r):
            x,y,u,v = roi(bounds[j][:4],hw)
            tile = patch[j-l,y:v,x:u].contiguous().cpu().numpy()
            item = vm.pack(tile,(x,y)) if tile.size else [0,0,0,0,'']
            if check:
                assert item==vm.pack(patch[j-l].cpu().numpy())
            size+=tile.nbytes
            packed.append(item)
    return packed,size


class Sensor:
    def __init__(self, arm):
        assert arm in ARMS and ultralytics.__version__=='8.4.191'
        self.seg = arm[0]=='S'
        self.end = arm[1]=='E'
        self.y = YOLO(str(fixed(*MODEL[arm[0]])))
        assert self.y.task==('segment' if self.seg else 'detect')
        assert [self.y.names[i] for i in [2,3,5,7]]==['car','motorcycle','bus','truck']
        head = self.y.model.model[-1]
        assert head.cv2 is not None and hasattr(head,'one2one_cv2')
        self.y.model.end2end=self.end
        self.shape = None
        def record(_, args):
            self.shape=list(args[0].shape)
        self.hook = self.y.model.model[0].register_forward_pre_hook(record)
        self.params = dict(imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,
                           quantize=16,rect=True,verbose=False,save=False,
                           nms=False if self.end else None, retina_masks=True)
        self(np.zeros((*HW,3),np.uint8))

    @torch.inference_mode()
    def __call__(self, frame, check=False):
        start=timer()
        self.shape=None
        ret=self.y.predict(frame,predictor=Capture if self.seg else None,**self.params)
        pred=self.y.predictor
        assert len(ret)==1 and pred.model.fp16 and bool(pred.model.end2end)==self.end
        assert pred.args.nms is self.params['nms']
        assert self.shape[:2]==[1,3] and max(self.shape[2:])==960
        if frame.shape[:2]==HW:
            assert self.shape==[1,3,544,960]
        rows=ret[0].boxes.data.cpu().tolist()
        assert all(0<=b[0]<b[2]<=frame.shape[1] and 0<=b[1]<b[3]<=frame.shape[0]
                   and b[4]>=.25 and b[5] in (2,3,5,7) for b in rows)
        pred.results=None
        torch.cuda.synchronize()
        mid=timer()
        result={'b':rows}
        if self.seg:
            raw=pred.raw
            pred.raw=None
            result['m'],result['bytes']=masks(raw,rows,frame.shape[:2],check)
        torch.cuda.synchronize()
        result['ms']=[(mid-start)*1000,(timer()-mid)*1000]
        return result
