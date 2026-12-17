"""A stand-alone, point-based vehicle detector. Image in, candidate boxes out."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from torchvision.ops import nms

SIDE = 384
STRIDES = (4, 8, 16)
BOUNDS = (0., 48., 96., float("inf"))


def block(c, n):
    return nn.Sequential(nn.Conv2d(c, n, 3, padding=1, bias=False),
                         nn.BatchNorm2d(n), nn.SiLU())


class Pyramid(nn.Module):
    def __init__(self, state=None):
        super().__init__()
        net = resnet18(weights=None)
        if state is not None:
            net.load_state_dict(state, strict=True)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.blocks = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.lateral = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in (64, 128, 256, 512)])
        self.fuse = nn.ModuleList([block(64, 64) for _ in STRIDES])
        self.shared = nn.Sequential(block(64, 64), block(64, 64), nn.Conv2d(64, 5, 1))
        with torch.no_grad():
            self.shared[-1].weight.normal_(std=.01)
            self.shared[-1].bias.zero_()
            self.shared[-1].bias[0] = -4.
        self.register_buffer("mean", torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer("std", torch.tensor([.229,.224,.225]).view(1,3,1,1))

    def forward(self, rgb, gain=None):
        x = rgb.permute(0,3,1,2).float() / 255.
        if gain is not None:
            x = ((x-.45)*gain[:,:1]+.45+gain[:,1:]).clamp(0.,1.)
        x = self.stem((x-self.mean)/self.std)
        laterals = []
        for module, project in zip(self.blocks, self.lateral):
            x = module(x)
            laterals.append(project(x))
        for j in (2,1,0):
            laterals[j] = laterals[j]+F.interpolate(laterals[j+1], scale_factor=2, mode="nearest")
        return torch.cat([self.shared(m(z)).permute(0,2,3,1).flatten(1,2)
                          for m,z in zip(self.fuse, laterals[:3])], dim=1).float()


def points(height, width):
    result = []
    for s in STRIDES:
        ys, xs = np.mgrid[:height//s,:width//s]
        result.append(np.stack(((xs+.5)*s,(ys+.5)*s,np.full_like(xs,s)), -1).reshape(-1,3))
    return np.concatenate(result).astype(np.float32)


GRID = points(SIDE,SIDE)
DELTAS = np.mgrid[-1:2,-1:2].reshape(2,-1).T[:,::-1]


def targets(boxes, zone):
    """Allocate subregions near each center, smaller object first on conflict."""
    valid = ((GRID[:,:2]>=zone[:2]) & (GRID[:,:2]<=zone[2:])).all(1)
    labels = np.zeros((len(GRID), 5), np.float32)
    labels[:,0] = valid.astype(np.float32)
    wh = boxes[:,2:]-boxes[:,:2]
    centers = (boxes[:,2:]+boxes[:,:2])/2
    size = np.sqrt(wh.prod(1))
    inside = ((centers>=zone[:2]) & (centers<=zone[2:])).all(1)
    order = np.argsort(size, kind="stable")
    start = 0
    for s,lo,hi in zip(STRIDES,BOUNDS,BOUNDS[1:]):
        width = SIDE//s
        use = order[(inside & (size>=lo) & (size<hi))[order]]
        cells = np.floor(centers[use,None]/s).astype(int) + DELTAS
        xy = (cells+.5)*s
        ok = (cells>=0).all(2) & (cells<width).all(2)
        ok &= (np.abs(xy-centers[use,None]) < .4*wh[use,None]).all(2)
        ij = start + cells[...,0]+width*cells[...,1]
        unique, first = np.unique(ij[ok], return_index=True)
        obj = use[np.where(ok)[0][first]]
        delta = np.hstack([GRID[unique,:2]-boxes[obj,:2],boxes[obj,2:]-GRID[unique,:2]])/s
        labels[unique,0] = 2.
        labels[unique,1:] = delta
        start += width**2
    return labels


def distances(raw):
    return 4.*torch.exp(raw.clamp(-4.,3.))


def criterion(output, labels):
    # Dense tensor math avoids device-to-host index synchronization.
    truth = labels[...,1:]
    pred = distances(output[...,1:])
    active = labels[...,0] == 2
    count = active.sum().clamp(min=1)
    def area(t):
        return (t[...,0]+t[...,2])*(t[...,1]+t[...,3])
    inter = area(torch.minimum(pred,truth))
    union = area(pred)+area(truth)-inter
    enclosure = area(torch.maximum(pred, truth))
    iou = inter/union.clamp_min(.0001)
    giou = iou-(enclosure-union)/enclosure.clamp_min(.0001)
    reg = ((1-giou)*active).sum()/count
    score = active*(.25+.75*iou.detach())
    logits = output[...,0]
    focal = F.binary_cross_entropy_with_logits(logits,score,reduction="none")
    cls = (focal*(logits.sigmoid()-score).square()*(labels[...,0]>0)).sum()/count
    return cls + 2*reg, torch.stack((cls.detach(),reg.detach(),count.float()))


def decode(raw, height, width):
    h,w = math.ceil(height/32)*32, math.ceil(width/32)*32
    grid = torch.from_numpy(points(h,w)).to(raw.device)
    if len(raw)!=len(grid):
        raise ValueError("bad feature shape")
    confidence = raw[:,0].sigmoid()
    xy = grid[:,:2]
    valid = (confidence>=.05)&(xy[:,0]<width)&(xy[:,1]<height)
    extent = distances(raw[valid,1:])*grid[valid,2:]
    boxes = torch.cat((xy[valid]-extent[:,:2],xy[valid]+extent[:,2:]),1)
    boxes[:,::2].clamp_(0,width)
    boxes[:,1::2].clamp_(0,height)
    scores = confidence[valid]
    keep = nms(boxes, scores, .50)
    return torch.cat((boxes[keep],scores[keep,None]),1).cpu().numpy().astype(float)


@torch.inference_mode()
def candidates(model, bgr):
    h,w = bgr.shape[:2]
    if bgr.ndim != 3 or bgr.shape[2]!=3 or bgr.dtype!=np.uint8 or min(h,w)<1:
        raise ValueError("expected a uint8 BGR image")
    padded = np.full((math.ceil(h/32)*32,math.ceil(w/32)*32,3),114,np.uint8)
    padded[:h,:w] = bgr[:,:,::-1]
    rgb = torch.from_numpy(padded).unsqueeze(0).to(next(model.parameters()).device)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=rgb.is_cuda):
        values = model(rgb)[0]
    return decode(values,h,w)
