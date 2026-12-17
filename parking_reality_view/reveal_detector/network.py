"""Frozen I features and a small trainable two-view position head. Inference sees pixels only."""
from common import (HERE, IOROOT, SLOT, I_SHA, I_CFG, V8_SHA, SEED,
                    HWEIGHT,H_SHA,fixed,require,sha)
import sys
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CHANNELS = 220
STRIDE = 8


def initialize():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def layout(shape, grid):
    h,w = shape[:2]
    gh,gw = grid
    ratio = min(gw*STRIDE/w,gh*STRIDE/h)
    sx,sy = round(w*ratio),round(h*ratio)
    return ratio, (gw*STRIDE-sx)//2, (gh*STRIDE-sy)//2


def local_pixels(x):
    """Four RGB patches and sixteen luminance patches per cell, no extra picture read."""
    rgb = F.pixel_unshuffle(F.avg_pool2d(x,4),2)
    lum = F.pixel_unshuffle(F.avg_pool2d(x.mean(dim=1,keepdim=True),2),4)
    return torch.cat((rgb,lum),dim=1)*2-1


class Extractor:
    def __init__(self):
        fixed(IOROOT/'training/I/weights.pt',I_SHA)
        fixed(IOROOT/'training/I/result.json',I_CFG)
        fixed(SLOT/'yolov8m.pt',V8_SHA)
        sys.path.insert(0,str(HERE.parent/'parking_detector'))
        from direct import adapted
        self.detector, path = adapted('I')
        require(sha(path)==I_SHA, 'wrong I')
        blocks = self.detector.model.model
        self.hooks = [blocks[0].register_forward_pre_hook(lambda m,x: self.capture_input(m,x)),
                      blocks[-1].register_forward_pre_hook(lambda m,x: self.capture_features(m,x))]

    def capture_input(self, unused, args):
        self.rgb = local_pixels(args[0])

    def capture_features(self, unused, args):
        self.p3 = args[0][0].clone()

    @torch.inference_mode()
    def __call__(self, image):
        self.p3 = self.rgb = None
        z = self.detector.predict(image,imgsz=960,classes=[0],conf=.25,iou=.60,device=0,
                                  batch=1,quantize=16,rect=True,verbose=False,save=False)[0]
        require(self.detector.predictor.model.fp16, 'need fp16 backbone')
        x = torch.cat((self.p3,self.rgb),dim=1)
        self.p3 = self.rgb = None
        require(x.shape[1]==CHANNELS and x.shape[0]==1 and x.dtype==torch.float16, 'features')
        return x[0], z.boxes.xyxy.cpu().numpy().astype(float)


class High:
    def __init__(self):
        from ultralytics import YOLO
        self.net = YOLO(str(fixed(HWEIGHT,H_SHA)))
        self.net.model.end2end = True

    @torch.inference_mode()
    def __call__(self, x):
        pred = self.net.predict(x,imgsz=1536,conf=.25,iou=.60,classes=[2,3,5,7],device=0,
                                batch=1,quantize=16,rect=True,verbose=False,save=False,
                                retina_masks=True,nms=False)[0]
        require(self.net.predictor.model.fp16 and self.net.predictor.model.end2end, 'H config')
        return pred.boxes.xyxy.cpu().numpy().astype(float)


def layer(n, k, size=3):
    return nn.Sequential(nn.Conv2d(n,k,size,padding=size//2,bias=False),
                         nn.BatchNorm2d(k),nn.SiLU())


class ChangeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = layer(192,48,1)
        self.reduce = layer(3*(48+28),64,1)
        self.context = nn.Sequential(layer(64,64),layer(64,64))
        self.spatial = nn.Sequential(layer(64,48),nn.Conv2d(48,5,1))
        self.arrival = nn.Sequential(layer(64,48),nn.Conv2d(48,1,1))
        with torch.no_grad():
            self.spatial[-1].bias.copy_(torch.tensor([-3.5,.5,.5,1.5,1.5]))
            self.arrival[-1].bias.fill_(-3.5)

    def forward(self, before, now):
        x = torch.cat((before,now),dim=0)
        key = torch.cat((self.shared(x[:,:192]),x[:,192:]),dim=1)
        prev,cur = key.chunk(2,dim=0)
        z = self.reduce(torch.cat((cur,prev,(cur-prev).abs()),dim=1))
        z = z + self.context(z)
        pos = self.spatial(z)
        return torch.cat((pos[:,:1],self.arrival(z),pos[:,1:]),dim=1)


def target(yesterday, current, shape, grid):
    """Center heatmaps, sub-cell offsets, log box extent. Only for training."""
    r,dx,dy = layout(shape,grid)
    gh,gw = grid
    y = np.zeros((7,gh,gw),np.float32)
    x0,y0,w,h = current['zone']
    xs,ys = ((np.arange(gw)+.5)*8-dx)/r, ((np.arange(gh)+.5)*8-dy)/r
    y[6] = ((ys>=y0)&(ys<=y0+h))[:,None]&((xs>=x0)&(xs<=x0+w))
    ids = {a[4] for a in yesterday['cars']}
    n = collisions = 0
    for x,v,a,b,k,_ in current['cars']:
        if not (x0<=x+a/2<=x0+w and y0<=v+b/2<=y0+h):
            continue
        u = ((x+a/2)*r+dx)/8
        t = ((v+b/2)*r+dy)/8
        row,col = int(t),int(u)
        require(0<=row<gh and 0<=col<gw, 'center outside')
        n += 1
        if y[0,row,col]:
            collisions += 1
            continue
        y[:,row,col] = [1,int(k not in ids),u-col,t-row,np.log(a*r/8),np.log(b*r/8),1]
    return y,(n,collisions)


def training_loss(pred, y):
    out = pred.float()
    heat = y[:,:2].float()
    # Shoulders penalize near misses less than unrelated peaks.
    pos = F.max_pool2d(heat,3,1,1)
    w = torch.where((pos>0)&(heat==0),.15,1.)*y[:,6:7].float()
    prob = out[:,:2].sigmoid()
    terms = F.binary_cross_entropy_with_logits(out[:,:2],heat,reduction='none')
    terms = terms*((prob-heat)**2)*w
    losses = terms.sum(dim=(0,2,3))/heat.sum(dim=(0,2,3)).clamp(min=1)
    loc = F.smooth_l1_loss(out[:,2:6],y[:,2:6].float(),beta=.1,reduction='none')
    loc = (loc*heat[:,:1]).sum()/heat[:,:1].sum().clamp(min=1)
    return losses.sum()+1.5*loc, torch.stack((losses[0],losses[1],loc)).detach()


@torch.inference_mode()
def proposals(head, before, current, shape):
    """Per-image detections before matching; no camera, date, identity or manual region."""
    out = head(before[None],current[None]).float()
    confidence = out[:,:2].sigmoid()
    keep = (confidence>=.05)&(confidence==F.max_pool2d(confidence,3,1,1))
    _,arm,row,col = torch.where(keep)
    delta = out[0,2:4,row,col].T.clamp(-.5,1.5)
    wh = out[0,4:6,row,col].T.clamp(-1,5).exp()
    ratio,dx,dy = layout(shape,out.shape[-2:])
    center = torch.stack((col,row),dim=1).float()+delta
    top = (center-wh/2)*8
    low = (center+wh/2)*8
    boxes = torch.cat((top,low),dim=1)
    scores = confidence[0,arm,row,col]
    packed = torch.cat((boxes,scores[:,None],arm[:,None].float()),dim=1).cpu().numpy().astype(float)
    h,w = shape[:2]
    packed[:,:4] = np.clip((packed[:,:4]-[dx,dy,dx,dy])/ratio,0,[w,h,w,h])
    sel = ((packed[:,2:4]-packed[:,:2]).min(1)>0)
    return tuple(packed[sel&(packed[:,5]==k),:5] for k in (0,1))
