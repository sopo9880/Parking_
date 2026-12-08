"""Controlled detection benchmark. Count labels are accepted only by the evaluator."""
import argparse
from collections import defaultdict
from dataclasses import asdict,dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil
import torch
from ultralytics import RTDETR,YOLO

from frames82 import DEMO,DEMO_END,INDICES,RULE,VIEWS,frame_file,image_read,image_write,save
from reconstruct import panel_quads
from restore82 import NeuralRestore,contrast,resize,suppress_reflection,temporal

CLASSES=RULE["detection"]["classes"]
CONF=RULE["detection"]["primary_conf"]
IOU=RULE["detection"]["iou"]


@dataclass(frozen=True)
class Arm:
    name: str
    model: str="yolov8n-seg"
    transform: str="r77"
    imgsz: int=480
    tiles: int=0
    overlap: float=0.0
    merge: str="nms"
    conf: float=CONF
    iou: float=IOU
    scope: str="core"


ARMS=(
    Arm("r81"),Arm("n640",imgsz=640),Arm("n960",imgsz=960),Arm("n1280",imgsz=1280),Arm("n1536",imgsz=1536),
    Arm("n1920",imgsz=1920,scope="dev"),
    Arm("raw",transform="raw",imgsz=960),Arm("native",transform="native",imgsz=960),
    Arm("contrast",transform="contrast",imgsz=960),Arm("glare",transform="glare",imgsz=960),
    Arm("bicubic2",transform="bicubic2",imgsz=960),Arm("bicubic4",transform="bicubic4",imgsz=1536),
    Arm("lanczos2",transform="lanczos2",imgsz=960),Arm("lanczos4",transform="lanczos4",imgsz=1536),
    Arm("temporal_denoise",transform="temporal_denoise",imgsz=960),
    Arm("temporal_sr",transform="temporal_sr",imgsz=960),
    Arm("esr2",transform="esr2",imgsz=960),Arm("esr4",transform="esr4",imgsz=1536),
    Arm("swin4",transform="swin4",imgsz=1536),
    Arm("sahi2",imgsz=640,tiles=2),Arm("sahi3",imgsz=640,tiles=3),
    Arm("sahi_overlap",imgsz=640,tiles=2,overlap=.25),
    Arm("sahi_nmm",imgsz=640,tiles=2,overlap=.25,merge="greedy"),
    Arm("sahi_soft",imgsz=640,tiles=2,overlap=.25,merge="soft"),
    Arm("sahi_adaptive",transform="native",imgsz=640,tiles=-2,overlap=.25),
    Arm("esr2_sahi",transform="esr2",imgsz=640,tiles=2,overlap=.25,merge="greedy"),
    Arm("v8s",model="yolov8s",transform="native",imgsz=960),
    Arm("v8m",model="yolov8m",transform="native",imgsz=960),
    Arm("v8m_r77",model="yolov8m",imgsz=960),Arm("v8m_r77_480",model="yolov8m",imgsz=480),Arm("n_960_source_highconf",imgsz=960,conf=.35),
    Arm("v8l",model="yolov8l",transform="native",imgsz=960),
    Arm("v8m_seg",model="yolov8m-seg",transform="native",imgsz=960),
    Arm("v26n",model="yolo26n-seg",transform="native",imgsz=960),
    Arm("v26s",model="yolo26s-seg",transform="native",imgsz=960),
    Arm("v26m",model="yolo26m-seg",transform="native",imgsz=960),
    Arm("v26x",model="yolo26x-seg",transform="native",imgsz=960,scope="dev"),
    Arm("rtdetr",model="rtdetr-l",transform="native",imgsz=640),
    Arm("n_conf15",conf=.15,scope="dev"),Arm("n_conf35",conf=.35,scope="dev"),Arm("n_conf50",conf=.50,scope="dev"),
    Arm("n_iou45",iou=.45,scope="dev"),Arm("n_iou75",iou=.75,scope="dev"),
    Arm("n_native_seed",transform="native",imgsz=640),Arm("v26m_640",model="yolo26m-seg",transform="native",imgsz=640),
)
NEURAL={"esr2":"RealESRGAN_x2plus.pth","esr4":"RealESRGAN_x4plus.pth","swin4":"SwinIR_x4.pth"}
GENERATED={"bicubic2","bicubic4","lanczos2","lanczos4","esr2","esr4","swin4","temporal_denoise","temporal_sr",
           "contrast","glare"}


def checkpoint(a,model):
    for folder in (a.weights,a.legacy,a.legacy/"user_data/autonomous_research/yolo26_detector_comparison_01/weights"):
        path=folder/(model+".pt")
        if path.is_file():
            return path
    raise FileNotFoundError(model)


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def monitor_state():
    cmd=["nvidia-smi","--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits"]
    try:
        return list(map(int,subprocess.check_output(cmd,timeout=3,text=True).splitlines()[0].split(",")))
    except (OSError,ValueError,subprocess.TimeoutExpired):
        return None


def load_model(arm,path):
    return (RTDETR if arm.model.startswith("rtdetr") else YOLO)(str(path))


def iou(a,b):
    l=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return l*h/max((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-l*h,1e-9)


def simple_merge(rows,kind,threshold,conf):
    active=list(rows)
    result=[]
    while active:
        active.sort(key=lambda d:-d["score"])
        best=active.pop(0)
        result.append(best)
        next_up=[]
        for item in active:
            x=iou(best["box"],item["box"])
            if kind=="soft":
                score=item["score"]*np.exp(-x*x/.5) if x>=.25 else item["score"]
                if score>=conf:
                    next_up.append({**item,"score":float(score)})
            elif x<threshold:
                next_up.append(item)
        active=next_up
    return result


def merge(rows,arm):
    if arm.merge!="greedy":
        return simple_merge(rows,arm.merge,.55,arm.conf)
    from sahi.postprocess.combine import GreedyNMMPostprocess
    from sahi.prediction import ObjectPrediction
    objects=[ObjectPrediction(bbox=d["box"],category_id=d["class"],category_name=str(d["class"]),
                             score=d["score"]) for d in rows]
    joined=GreedyNMMPostprocess(match_threshold=.55,match_metric="IOU",class_agnostic=True)(objects)
    return [{"box":d.bbox.to_xyxy(),"score":d.score.value,"class":d.category.id,"evidence":"sahi-merged"} for d in joined]


def infer(model,arm,images):
    results=model.predict(images,device="cuda",imgsz=arm.imgsz,conf=arm.conf,iou=arm.iou,
                          classes=CLASSES,quantize=16,verbose=False,agnostic_nms=False,max_det=150)
    sizing=[tuple(result.orig_shape)==im.shape[:2] for result,im in zip(results,images,strict=True)]
    if not all(sizing):
        raise RuntimeError("Predictor returned a different source shape")
    para=model.predictor.args
    if int(para.imgsz)!=arm.imgsz or para.conf!=arm.conf or para.iou!=arm.iou or list(para.classes)!=CLASSES or para.quantize!=16:
        raise RuntimeError(f"Applied detector settings differ from registered arm {arm.name}")
    return [[{"box":box[:4].tolist(),"score":float(box[4]),"class":int(box[5]),"evidence":"full"}
             for box in result.boxes.data.detach().cpu().float().numpy()] for result in results]


def tiles(model,arm,frame,base):
    from sahi.slicing import slice_image
    h,w=frame.shape[:2]
    n=abs(arm.tiles)
    tile_h,tile_w=int(np.ceil(h/n)),int(np.ceil(w/n))
    sliced=slice_image(cv.cvtColor(frame,cv.COLOR_BGR2RGB),slice_height=tile_h,slice_width=tile_w,
                       overlap_height_ratio=arm.overlap,overlap_width_ratio=arm.overlap,auto_slice_resolution=False)
    pieces=list(zip(sliced.images,sliced.starting_pixels,strict=True))
    if arm.tiles<0:
        small=[d for d in base if (d["box"][2]-d["box"][0])*(d["box"][3]-d["box"][1])<.013*h*w]
        def score(piece):
            im,(x,y)=piece
            contrast_score=float(cv.Laplacian(cv.cvtColor(im,cv.COLOR_RGB2GRAY),cv.CV_32F).var())
            supports=sum(x<=((d["box"][0]+d["box"][2])/2)<x+tile_w and
                         y<=((d["box"][1]+d["box"][3])/2)<y+tile_h for d in small)
            return min(1,contrast_score/900)+supports
        pieces=sorted(pieces,key=score,reverse=True)[:4]
    found=list(base)
    for begin in range(0,len(pieces),6):
        batch=pieces[begin:begin+6]
        outputs=infer(model,arm,[np.ascontiguousarray(im[:,:,::-1]) for im,_ in batch])
        for rows,(im,(x,y)) in zip(outputs,batch,strict=True):
            ih,iw=im.shape[:2]
            for d in rows:
                a,b,c,e=d["box"]
                # Reject seam-clipped boxes only when a wider observation corroborates them.
                interior_cut=(a<2 and x>0) or (b<2 and y>0) or (c>iw-2 and x+iw<w) or (e>ih-2 and y+ih<h)
                translated=[a+x,b+y,c+x,e+y]
                if interior_cut and any(iou(translated,q["box"])>.25 for q in base):
                    continue
                found.append({**d,"box":translated,"evidence":"tile-seam" if interior_cut else "tile"})
    return merge(found,arm)


def variant(root,t,tile,kind,net):
    def im(t,key):
        return image_read(frame_file(root,t,key,tile))
    if kind=="raw" or kind=="native" or kind=="r77":
        return im(t,kind)
    if kind in ("contrast","glare"):
        return (contrast if kind=="contrast" else suppress_reflection)(im(t,"native"))
    if kind.startswith("temporal"):
        return temporal([im(j,"native") for j in range(t-4,t+1)],"sr" if kind.endswith("_sr") else "denoise")
    base=im(t,"r77")
    if kind in NEURAL:
        return net(base)
    return resize(base,int(kind[-1]),cv.INTER_CUBIC if kind.startswith("bicubic") else cv.INTER_LANCZOS4)


def normalized(rows,frame,transform,quad):
    h,w=frame.shape[:2]
    if transform=="raw":
        source=np.asarray(quad,np.float32)*2
        ox,oy,_,_=cv.boundingRect(source)
        dst=np.float32([[-.02,-.05],[1.02,-.05],[1.02,1.02],[-.02,1.02]])
        H=cv.getPerspectiveTransform(source,dst)
        native_polygon=source-[ox,oy]
    output=[]
    for row in rows:
        a,b,c,d=row["box"]
        if transform=="raw":
            foot=(float((a+c)/2),float(d))
            if cv.pointPolygonTest(native_polygon.astype(np.float32),foot,True)<-8:
                continue
            points=np.float32([[[a+ox,b+oy],[c+ox,b+oy],[c+ox,d+oy],[a+ox,d+oy]]])
            mapped=cv.perspectiveTransform(points,H)[0]
            box=np.r_[mapped.min(axis=0),mapped.max(axis=0)]*[480,270,480,270]
        else:
            box=np.asarray(row["box"])*[480/w,270/h,480/w,270/h]
        box=np.clip(box,[0,0,0,0],[480,270,480,270])
        if (box[2]-box[0])*(box[3]-box[1])>=8:
            output.append({**row,"box":np.round(box,3).tolist()})
    return output


def percentile(series):
    return np.quantile(series,[.50,.95,.99]).tolist()


def run_arm(a,arm,frames,grid,overall,done,total):
    path=checkpoint(a,arm.model)
    if arm.name=="r81" and (arm.imgsz,arm.conf,arm.iou,CLASSES)!=(480,.25,.6,[1,2,3,5,7]):
        raise RuntimeError("Frozen R81 detector configuration changed")
    if arm.imgsz%32 or not (0<arm.conf<1 and 0<arm.iou<1) or arm.merge not in ("nms","soft","greedy"):
        raise ValueError(f"Invalid detector plan for {arm.name}")
    model=load_model(arm,path)
    restoring=NEURAL.get(arm.transform)
    net=NeuralRestore(a.weights/restoring) if restoring else None
    torch.cuda.reset_peak_memory_stats()
    timings=defaultdict(list)
    util=[]
    rss=0
    proc=psutil.Process()
    start=perf_counter()
    folder=a.output/arm.name
    folder.mkdir(exist_ok=True)
    save(folder/"requested.json",{"arm":asdict(arm),"classes":CLASSES,"quantize":16,
                                "model_weight_sha256":checksum(path),
                                "restorer_sha256":checksum(a.weights/restoring) if restoring else None})
    quad=dict(zip(VIEWS,[panel_quads(grid)[i] for i in INDICES]))
    with (folder/"predictions.jsonl").open("w",encoding="utf-8") as file:
        for index,t in enumerate(frames):
            tick=perf_counter()
            images=[variant(a.frames,t,tile,arm.transform,net) for tile in VIEWS]
            et=perf_counter()
            full=infer(model,arm,images)
            if arm.tiles:
                full=[tiles(model,arm,im,pred) for im,pred in zip(images,full,strict=True)]
            torch.cuda.synchronize()
            end=perf_counter()
            timings["prep_ms_per_panel"].append((et-tick)*1000/3)
            timings["detector_ms_per_panel"].append((end-et)*1000/3)
            timings["pipeline_ms_per_panel"].append((end-tick)*1000/3)
            for tile,im,rows in zip(VIEWS,images,full,strict=True):
                found=normalized(rows,im,arm.transform,quad[tile])
                file.write(json.dumps({"frame":t,"tile":tile,"boxes":found},separators=(",",":"))+"\n")
                if t in (180,1080,1900,DEMO):
                    destination=folder/f"{tile}-{t}.png"
                    image_write(destination,im)
            if index%12==0:
                rss=max(rss,proc.memory_info().rss/2**20)
                state=monitor_state()
                if state is not None:
                    util.append(state)
            if index and index%24==0:
                now=perf_counter()
                remaining=(now-start)*(len(frames)-index)/(index+1)
                print(f"{arm.name} {index}/{len(frames)} | total {now-overall:.0f}s | stage {now-start:.0f}s "
                      f"| stage ETA {remaining:.0f}s | overall ETA {(now-overall+remaining)*(total/(done+index/len(frames)+1))-(now-overall):.0f}s",flush=True)
    para=model.predictor.args
    meta={"arm":asdict(arm),"applied_predictor":{"conf":para.conf,"imgsz":para.imgsz,"iou":para.iou,
            "classes":para.classes,"quantize":para.quantize,"actual_model_fp16":bool(model.predictor.model.fp16)},
          "weight_sha256":checksum(path),"weight_bytes":path.stat().st_size,"restoration_weight_sha256":
            checksum(a.weights/restoring) if restoring else None,"n":len(frames)*3,
          "elapsed_seconds":perf_counter()-start,"latency":{key:percentile(v) for key,v in timings.items()},
          "peak_cuda_allocated_MiB":torch.cuda.max_memory_allocated()/2**20,
          "peak_cuda_reserved_MiB":torch.cuda.max_memory_reserved()/2**20,"peak_sampled_cpu_RSS_MiB":rss,
          "gpu_device_util_p50_p95_p99":percentile(np.asarray(util)[:,0]) if util else None,
          "sampled_system_VRAM_MiB_max":max(x[1] for x in util) if util else None,
          "restoration_only_is_candidate":arm.transform in GENERATED}
    save(folder/"metrics.json",meta)
    print(f"{arm.name} | {len(frames)*3} panels | {meta['elapsed_seconds']:.1f}s",flush=True)
    del model,net
    torch.cuda.empty_cache()


def main(a):
    cv.setNumThreads(4)
    torch.set_num_threads(4)
    os.environ["YOLO_OFFLINE"]="true"
    a.output.mkdir(parents=True,exist_ok=True)
    frames=json.loads((a.frames/"manifest.json").read_bytes())["frame_ticks"]
    grid=np.asarray(json.loads(a.monitor.read_bytes())["monitor_grid"]["grid_xy"])
    print(f"{torch.cuda.get_device_name()} | local frames only",flush=True)
    save(a.output/"environment.json",{"python":platform.python_version(),"os":platform.platform(),
        "torch":torch.__version__,"cuda":torch.version.cuda,"device":torch.cuda.get_device_name(),
        "cv":cv.__version__,"sahi":importlib.metadata.version("sahi"),"ultralytics":importlib.metadata.version("ultralytics"),
        "protocol_sha256":checksum(Path(__file__).with_name("protocol.json")),"arms":[asdict(arm) for arm in ARMS]})
    arms=[arm for arm in ARMS if (not a.arms or arm.name in a.arms.split(","))]
    if not arms:
        raise SystemExit("No matching arms")
    start=perf_counter()
    for i,arm in enumerate(arms):
        chosen=[t for t in frames if t<1200] if arm.scope=="dev" else frames
        if a.dev:
            chosen=[t for t in chosen if t<1200]
        try:
            run_arm(a,arm,chosen,grid,start,i,len(arms))
        except (torch.cuda.OutOfMemoryError,RuntimeError,ImportError,FileNotFoundError) as e:
            torch.cuda.empty_cache()
            save(a.output/f"{arm.name}-failure.json",{"arm":asdict(arm),"error":str(e)})
            print(f"{arm.name} failed: {e}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("frames","monitor","weights","legacy","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--arms")
    p.add_argument("--dev",action="store_true")
    main(p.parse_args())
