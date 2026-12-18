from pathlib import Path
import os,time
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingBatchIsolation20261218/ultralytics'))
from bis_io import *
from bis_match import *
from collections import Counter
import torch,cv2,ultralytics
from ultralytics import YOLO
@torch.inference_mode()
def main():
 torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and str(torch.__version__)=='2.11.0+cu128' and ultralytics.__version__=='8.4.191';net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;batchlog=[];net.add_callback('on_predict_batch_start',lambda pred:batchlog.append(len(pred.batch[1])))
 def detect(ims):
    n=ims[0].shape[0];assert len(ims) in (1,3) and all(z.shape==(n,n,3) for z in ims);k=len(batchlog);z=net.predict(ims,imgsz=n,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=len(ims),quantize=16,rect=False,verbose=False,save=False,retina_masks=True,nms=False);assert len(z)==len(ims) and batchlog[k:]==[len(ims)] and net.predictor.model.fp16
    return [r.boxes.xyxy.cpu().numpy().astype(float).reshape(-1,4) for r in z]
 def batch(ims,other,arm):
    size=544 if arm=='H' else 480;base,geom=zip(*(fit(v,size) for v in ims));neigh=[fit(v,size)[0] for v in other]
    def one(xx,k):
        if arm=='M':return recover(detect([grid(xx)])[0],geom[k],corner(k))
        return recover(detect(list(xx))[k],geom[k],(0,0))
    if arm=='M':
        z=detect([grid(base)])[0];orig=[recover(z,geom[k],corner(k)) for k in range(3)]
    else:orig=[recover(z,g,(0,0)) for z,g in zip(detect(list(base)),geom)]
    alt=[]
    for k in range(3):
        zz=[t if j==k else neigh[j] for j,t in enumerate(base)];assert np.array_equal(zz[k],base[k]);alt.append(one(zz,k))
    return [[a.tolist(),b.tolist()] for a,b in zip(orig,alt)]
 rows,gp=split();seal=json.loads((prior.ST/'seal.json').read_bytes());hashes=[];bench=[]
 with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
    for j,idx in enumerate(gp):
        file=ST/(str(j)+'.json');old=legacy(j,rows,idx,seal);ims=[next(fetch(f,rows[i])) for i in idx]
        if not file.exists():
            other=[next(fetch(f,rows[i])) for i in gp[(j+3)%len(gp)]];p={a:batch(ims,other,a) for a in ('B','H')};put(file,canonical(dict(ids=[rows[i]['pixel'] for i in idx],out=p)))
        hashes.append(sha(file.read_bytes()))
        if j<12:bench.append(dict(M=[grid([fit(x,480)[0] for x in ims])],B=[fit(x,480)[0] for x in ims],H=[fit(x,544)[0] for x in ims]))
        if j%6==5:print('public',j+1,flush=True)
 def timed(ims):
    torch.cuda.synchronize();t=time.perf_counter_ns();detect(ims);torch.cuda.synchronize();return (time.perf_counter_ns()-t)/1e6
 tm={a:[] for a in 'MBH'}
 for i in range(3):
    for a in 'MBH':timed(bench[i][a])
 for j,b in enumerate(bench):
    for i in range(3):
        order='MBH';k=(j+i)%3
        for a in order[k:]+order[:k]:tm[a].append(timed(b[a]))
 # Site boxes are only in memory. No site snapshots, timestamps, descriptors, or per-frame counts are written.
 file,rr=source('site');rr=sorted(rr,key=lambda x:x['pts'])[-124:];ii=[j*124//24 for j in range(24)];agg={a:Counter() for a in 'MH'}
 with file.open('rb') as f:
    for j,k in enumerate(ii):
        ims=list(fetch(f,rr[k]));other=list(fetch(f,rr[ii[(j+7)%24]]))
        for a in 'MH':
            pairs=batch(ims,other,a)
            for x,y in pairs:agg[a].update(stability(x,y))
 print('site complete',flush=True)
 put(ST/'seal.json',canonical(dict(packets=hashes,site=agg,bench=tm,prior=sha((prior.ST/'seal.json').read_bytes()),engine=[str(torch.__version__),ultralytics.__version__,torch.cuda.get_device_name(),WEIGHTS['Y'][1]],code={n:sha((P/n).read_bytes()) for n in ('PROTOCOL_ko.md','observe.py','bis_io.py','bis_match.py')})))
if __name__=='__main__':main()

