"""Offline visual descriptors; no OCR and no service calls."""
import argparse
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import onnxruntime as ort
import psutil
import torch
from torchvision.models import resnet50

from detect82 import iou,monitor_state
from frames82 import VIEWS,save
from observe83 import checksum,stream

RULE=json.loads(Path(__file__).with_name("protocol.json").read_bytes())
MEAN=np.array([.485,.456,.406],np.float32)
STD=np.array([.229,.224,.225],np.float32)


def norm(a,axis=-1):
    return a/np.maximum(np.linalg.norm(a,axis=axis,keepdims=True),1e-9)


def crop(image,box):
    h,w=image.shape[:2]
    a,b,c,d=np.rint(box).astype(int)
    a,c=max(0,a),min(w,c)
    b,d=max(0,b),min(h,d)
    return image[b:d,a:c]


def visual(image):
    hsv=cv.cvtColor(image,cv.COLOR_BGR2HSV)
    lum=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
    hist=cv.calcHist([hsv],[0,1],None,[12,5],[0,180,0,256]).reshape(-1)
    hist=np.sqrt(hist/max(hist.sum(),1))
    edge=cv.Sobel(cv.resize(lum,(64,40)),cv.CV_32F,1,0)
    vertical=cv.Sobel(cv.resize(lum,(64,40)),cv.CV_32F,0,1)
    orient=(np.degrees(np.arctan2(vertical,edge))%180)
    shape=np.histogram(orient,bins=12,range=(0,180),weights=np.hypot(edge,vertical))[0].astype(np.float32)
    return norm(np.r_[hist,norm(shape)*.45]).astype(np.float32),{
        "edge_energy":float(np.abs(edge).mean()),"gray_std":float(lum.std()),
        "reflective_pixels_proxy":float(((hsv[:,:,2]>=235)&(hsv[:,:,1]<50)).mean())}


def tensor(images,size):
    data=np.stack([cv.resize(x,size,interpolation=cv.INTER_AREA)[:,:,::-1] for x in images]).astype(np.float32)/255
    return np.ascontiguousarray(((data-MEAN)/STD).transpose(0,3,1,2))


class Features:
    def __init__(self,root):
        self.paths={"osnet":root/"vehicle-osnet.onnx","resnet":root/"resnet50.pth"}
        options=ort.SessionOptions()
        options.log_severity_level=3
        options.intra_op_num_threads=2
        options.inter_op_num_threads=1
        self.osnet=ort.InferenceSession(str(self.paths["osnet"]),sess_options=options,providers=["CPUExecutionProvider"])
        self.input=self.osnet.get_inputs()[0]
        self.resnet=resnet50(weights=None)
        self.resnet.load_state_dict(torch.load(self.paths["resnet"],map_location="cpu",weights_only=True))
        self.resnet.fc=torch.nn.Identity()
        self.resnet.eval().cuda()
        self.times={"osnet":[],"resnet":[],"handcrafted":[]}

    @torch.inference_mode()
    def infer(self,images):
        if not images:
            raise ValueError("Model feature batch must be nonempty")
        start=perf_counter()
        handmade,qualities=zip(*(visual(x) for x in images))
        step=perf_counter()
        shape=self.input.shape
        data=tensor(images,(208,208))
        if shape[0]==1:
            identity=np.vstack([self.osnet.run(None,{self.input.name:x[None]})[0] for x in data])
        else:
            identity=self.osnet.run(None,{self.input.name:data})[0]
        end=perf_counter()
        generic=self.resnet(torch.from_numpy(tensor(images,(224,224))).cuda()).cpu().numpy()
        elapsed=perf_counter()
        for k,v in (("handcrafted",step-start),("osnet",end-step),("resnet",elapsed-end)):
            self.times[k].append(1000*v/len(images))
        return np.asarray(handmade),norm(identity.reshape(len(images),-1)),norm(generic),qualities


def run(a):
    cv.setNumThreads(4)
    torch.set_num_threads(4)
    a.output.mkdir(parents=True,exist_ok=False)
    eng=Features(a.weights)
    torch.cuda.reset_peak_memory_stats()
    begin=perf_counter()
    evidence=[]
    handmade=[]
    identity=[]
    generic=[]
    images=[]
    rss=[]
    gpu=[]
    for camera,tile in enumerate(VIEWS):
        cap=cv.VideoCapture(str(a.r83/"reality-view"/tile/"cctv.mp4"))
        before=len(evidence)
        try:
            for row in stream(a.r83/"observations"/f"{tile}.jsonl"):
                ok,frame=cap.read()
                if not ok:
                    raise OSError(f"CCTV missing on {tile}/{row['frame']}")
                if row["frame"]%RULE["features"]["every_ticks"]:
                    continue
                for q in row["C"]["observed"]:
                    a1,b,c,d=q["box"]
                    if q["class"] not in (2,3,5,7) or q["confidence"]<.35 or d-b<19 or c-a1<16:
                        continue
                    pic=crop(frame,q["box"])
                    if min(pic.shape[:2])<13:
                        continue
                    overlaps=[iou(q["box"],v["box"]) for v in row["C"]["observed"] if q["id"]!=v["id"]]
                    images.append(pic.copy())
                    occ=max(overlaps,default=0.)
                    evidence.append({"camera":camera,"frame":row["frame"],"id":q["id"],"box":q["box"],
                        "class":q["class"],"rgb":np.median(pic.reshape(-1,3),axis=0).astype(int)[::-1].tolist(),"motion":q["motion"],"velocity":q["velocity_px_s"],
                        "confidence":q["confidence"],"neighbor_overlap_iou":occ,
                        "truncated":a1<4 or b<4 or c>476 or d>266,"size_px":[c-a1,d-b]})
                    if len(images)>=24:
                        f,g,h,quality=eng.infer(images)
                        handmade.extend(f);identity.extend(g);generic.extend(h)
                        for k,v in zip(evidence[-len(images):],quality,strict=True):
                            k.update(v)
                        images.clear()
                    if len(evidence)%480==0:
                        rss.append(psutil.Process().memory_info().rss/2**20)
                        gpu.append(monitor_state())
                        print(f"{tile} @ {row['frame']/2:.1f}s | {len(evidence)} appearance samples | elapsed {perf_counter()-begin:.1f}s",flush=True)
        finally:
            cap.release()
        print(tile,len(evidence)-before,"appearance observations",flush=True)
    if images:
        f,g,h,quality=eng.infer(images)
        handmade.extend(f);identity.extend(g);generic.extend(h)
        for k,v in zip(evidence[-len(images):],quality,strict=True):
            k.update(v)
    np.savez_compressed(a.output/"appearance.npz",handmade=np.asarray(handmade),osnet=np.asarray(identity),resnet=np.asarray(generic))
    save(a.output/"appearance-index.json",evidence)
    save(a.output/"metrics.json",{"samples":len(evidence),"elapsed_seconds":perf_counter()-begin,
        "cuda_peak_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,"cuda_peak_reserved_MiB":torch.cuda.max_memory_reserved()/2**20,
        "max_sampled_RSS_MiB":max(rss,default=None),"GPU_samples":gpu,
        "latencies_per_crop_ms_amortized_p50_p95_p99":{k:np.quantile(v,[.5,.95,.99]).tolist() for k,v in eng.times.items()},
        "weights":{k:checksum(v) for k,v in eng.paths.items()},"onnx_input":str(eng.input.shape),
        "runtime":{"osnet":"onnxruntime CPU","resnet":"torch CUDA","handcrafted":"OpenCV CPU",
                   "ort":ort.__version__,"torch":torch.__version__,"opencv":cv.__version__},
        "pixels":"local rectified 480x270 CCTV; detector boxes from frozen native stream projected to corresponding panel; no OCR"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("weights","r83","output"):
        p.add_argument(n,type=Path)
    run(p.parse_args())
