"""Four native views and their flips. Coarse density uses exactly frozen DHM01 coefficients."""
import os
from pathlib import Path
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingZoomWitness20261218/ultralytics'))
from zw_data import *
from witness import cores,undo,screened,agree
from density_math import pred
INIT=Path(os.environ.get('DS_INIT',Path.home()/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth'))
HASH='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
from ultralytics import YOLO
from torchvision.models import resnet18
from torch.nn import functional as F
from time import perf_counter
import cv2,numpy as np,torch
@torch.inference_mode()
def run():
    cv2.setNumThreads(1);torch.set_num_threads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False
    orig=read(ROOT/'reports/density-head/seal.json');assert orig['initial']==HASH and orig['parameters']==sha((ORIG/'parameters.npz').read_bytes())
    with np.load(ORIG/'parameters.npz') as f:fit=tuple(f['M'+str(j)] for j in range(4))
    backbone=resnet18(weights=None);backbone.load_state_dict(torch.load(fixed(INIT,HASH),map_location='cpu',weights_only=True));backbone=backbone.eval().cuda()
    mu=torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1);sd=torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)
    def density(im):
        rgb=cv2.cvtColor(cv2.resize(im,(1024,576),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        a=(torch.from_numpy(rgb).cuda().permute(2,0,1)[None].float()/255-mu)/sd;n=backbone
        a=n.layer2(n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(a))))));b=n.layer3(a)
        feat=torch.cat([op(t,(9,16)) for op in (F.adaptive_avg_pool2d,F.adaptive_max_pool2d) for t in (a,b)],dim=1)[0].permute(1,2,0).cpu().numpy()
        return pred(feat,fit)
    net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;assert net.model.yaml.get('end2end') is True
    def det(im):
        v=net.predict(im,imgsz=960,conf=.25,iou=.6,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0]
        assert net.predictor.model.fp16 and net.predictor.model.end2end;return v.boxes.xyxy.cpu().numpy().astype(float)
    rows,br,gr=split();handles=[r for g in extra.SETS for r in extra.picture_list(g)]
    with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as fh:
        for g in GROUPS:
            for j,r in enumerate(gr[g]):
                if packet(g,j).exists():continue
                if r[3]:
                    ck,px,im=extra.read(handles[r[1]]);assert ck==br[r[1]]['sha'] and px==r[0]
                else:im,=fetch(fh,rows[r[1]])
                h=getH(r);m=density(im);left=[];right=[];st=perf_counter()
                for core,crop in cores(im.shape[:2]):
                    x,y,u,b=crop;pic=im[y:b,x:u]
                    left.extend(undo(det(np.ascontiguousarray(pic)),core,crop,False))
                    right.extend(undo(det(np.ascontiguousarray(pic[:,::-1])),core,crop,True))
                w=screened(agree(left,right),h);s=screened(left,h)
                save(packet(g,j),dict(pixel=r[0],shape=im.shape[:2],M=m.tolist(),W=w.tolist(),R=s.tolist(),raw=[len(left),len(right)],ms=(perf_counter()-st)*1000))
            print('frozen',g,len(gr[g]),flush=True)
    a=dict(predictions=seal(gr),parameters=orig['parameters'],detector=WEIGHTS['Y'][1],code={f:sha((HERE/f).read_bytes()) for f in ('PROTOCOL_ko.md','observe.py','zw_data.py','witness.py')})
    put(STORE/'seal.json',canonical(a));print('SEALED',a['predictions'],flush=True)
if __name__=='__main__':run()
