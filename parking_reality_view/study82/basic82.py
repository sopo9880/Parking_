"""Load the pinned OpenMMLab BasicVSR++ model using torchvision deformable convolution."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from time import perf_counter

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torchvision.ops import deform_conv2d

from frames82 import VIEWS, frame_file, image_read, image_write, save

SOURCE="0a560bba9b79ebe78574e1d4cbbdd0e798e63568"


class Deform(nn.Conv2d):
    def __init__(self,*args,deform_groups,**kwargs):
        super().__init__(*args,**kwargs)
        self.deform_groups=deform_groups


def modulated(im,offset,mask,weight,bias,stride,padding,dilation,groups,deform_groups):
    if offset.shape[1]!=deform_groups*2*weight.shape[2]*weight.shape[3]:
        raise ValueError("Unexpected deformable grouping")
    return deform_conv2d(im,offset,weight,bias,stride,padding,dilation,mask)


class ConvModule(nn.Module):
    def __init__(self,in_channels,out_channels,kernel_size,stride,padding,norm_cfg,act_cfg):
        super().__init__()
        if norm_cfg is not None or (act_cfg is not None and act_cfg!={"type":"ReLU"}):
            raise ValueError("Unsupported SPyNet convolution options")
        self.conv=nn.Conv2d(in_channels,out_channels,kernel_size,stride,padding)
        self.activation=nn.ReLU(inplace=True) if act_cfg else nn.Identity()

    def forward(self,x):
        return self.activation(self.conv(x))


def constant_init(module,val,bias):
    nn.init.constant_(module.weight,val)
    nn.init.constant_(module.bias,bias)


def init_weight(module,scale=1):
    for layer in module.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(layer.weight)
            with torch.no_grad():
                layer.weight.mul_(scale)
                if layer.bias is not None:
                    layer.bias.zero_()


def make_layer(cls,n,**kwargs):
    return nn.Sequential(*(cls(**kwargs) for _ in range(n)))


def load(repo,weights):
    commit=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if commit!=SOURCE:
        raise RuntimeError("Unexpected BasicVSR++ source revision")
    root=repo/"mmagic/models"
    symbols=dict(BaseModule=nn.Module,ConvModule=ConvModule,modulated_deform_conv2d=modulated,
                 ModulatedDeformConv2d=Deform,constant_init=constant_init,default_init_weights=init_weight,
                 make_layer=make_layer)
    for name in ("utils/flow_warp.py","archs/sr_backbone.py","archs/upsample.py",
                 "editors/basicvsr/basicvsr_net.py","editors/basicvsr_plusplus_net/basicvsr_plusplus_net.py"):
        path=root/name
        source=path.read_text(encoding="utf-8")
        lines=[line for line in source.splitlines() if not line.startswith(
            ("from mmcv","from mmagic","from mmengine","from .","@MODELS.register_module"))]
        exec(compile("\n".join(lines),str(path),"exec"),symbols)
    model=symbols["BasicVSRPlusPlusNet"](mid_channels=64,num_blocks=7)
    state=torch.load(weights,map_location="cpu",weights_only=True)["state_dict"]
    model.load_state_dict({k.removeprefix("generator."):v for k,v in state.items() if k.startswith("generator.")},strict=True)
    return model.eval().cuda()


@torch.inference_mode()
def restore(model,frames):
    # REDS x4 model. Bound evaluation input to 240x135, use three past observations
    # and render only the latest output; batch padding is removed after upscaling.
    seq=[cv.resize(q,(240,135),interpolation=cv.INTER_AREA) for q in frames]
    seq=[cv.copyMakeBorder(q,0,1,0,0,cv.BORDER_REFLECT_101) for q in seq]
    tensor=torch.from_numpy(np.stack(seq)[:,:,:,::-1].copy()).permute(0,3,1,2)[None].to("cuda",dtype=torch.float32)/255
    out=model(tensor)[0,-1,:,:540,:960].float().clip(0,1).permute(1,2,0).cpu().numpy()
    return np.rint(out[:,:,::-1]*255).astype(np.uint8)


def main(a):
    model=load(a.source,a.weight)
    a.output.mkdir(parents=True,exist_ok=False)
    limits=[int(x) for x in a.ticks.split(",")]
    start=perf_counter()
    durations=[]
    torch.cuda.reset_peak_memory_stats()
    for t in limits:
        for tile in VIEWS:
            tick=perf_counter()
            seq=[image_read(frame_file(a.frames,i,"native",tile)) for i in range(t-3,t+1)]
            im=restore(model,seq)
            image_write(a.output/f"{tile}-{t}.png",im)
            durations.append(perf_counter()-tick)
            print(f"BasicVSR++ {tile} {t} | {durations[-1]:.2f}s",flush=True)
    with a.weight.open("rb") as file:
        sha=hashlib.file_digest(file,"sha256").hexdigest()
    save(a.output/"restore.json",{"checkpoint_sha256":sha,"source_revision":SOURCE,
        "shape":[240,135],"causal_frames":4,"elapsed_seconds":perf_counter()-start,
        "per_panel_p50_p95_p99_seconds":np.quantile(durations,[.5,.95,.99]).tolist(),
        "peak_cuda_allocated_MiB":torch.cuda.max_memory_allocated()/2**20})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","weight","frames","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--ticks",default="150,1050,1900,2040")
    main(p.parse_args())
