"""Wall-clock arrival replay; no live camera access. Repeated retained frames always traverse the real detector."""
from pathlib import Path
import os,sys,json,hashlib,zipfile,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingArrivalQueue20261218/ultralytics'))
sys.path[:0]=[str(ROOT/'vehicle_masks'),str(ROOT/'stale_grid_hold'),str(ROOT/'frame_freshness')]
from data import fixed,WEIGHTS
from records import sha,read,put,ARCHIVE,source_digest,DIGEST
from policy import grid
from scheduler import releases,Queue
from ultralytics import YOLO
import cv2,numpy as np,torch
STORE=Path(os.environ.get('AMQ01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingArrivalQueue20261218'));SETS=[(0,65),(3,153)]
def dst(sc,h,r,k):return STORE/'trials'/f'{sc}-{h}-{r}-{k}.json'
@torch.inference_mode()
def main():
    torch.manual_seed(0);torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;cv2.setNumThreads(1);source_digest()
    m=YOLO(str(fixed(*WEIGHTS['Y'])));m.model.end2end=True;assert m.model.yaml.get('end2end') is True
    def infer(raw):
        x=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        res=m.predict(x,imgsz=960,quantize=16,rect=True,retina_masks=True,batch=1,classes=[2],conf=.25,iou=.6,device=0,nms=False,verbose=False,save=False)[0]
        assert m.predictor.model.fp16 and m.predictor.model.end2end
        b=res.boxes.data.cpu().numpy().astype(np.float64);g=grid(b[:,:4],x.shape[:2]);torch.cuda.synchronize();return b,g
    with zipfile.ZipFile(ARCHIVE) as z:
        bundles=[[[z.read(f'c{start+c}/{b+i:08}.jpg') for i in range(40)] for c in range(3)] for start,b in SETS]
    for r in range(2):
        for sc,frame in enumerate(bundles):
            for h in (5,35):
                kk='FNQA';shift=(r*2+sc+int(h==35))%4;kk=kk[shift:]+kk[:shift]
                for k in kk:
                    path=dst(sc,h,r,k)
                    if path.exists():continue
                    for c in range(3):infer(frame[c][0])
                    events=releases(h);ix=0;rows=[];q=Queue(k);start=time.perf_counter()
                    while True:
                        t=time.perf_counter()-start
                        while ix<len(events) and events[ix][0]<=t:
                            _,c,i=events[ix];q.admit(c,i);ix+=1
                        item=q.pop()
                        if item is None:
                            if ix==len(events):break
                            time.sleep(max(0,events[ix][0]-t));continue
                        c,i=item;b,g=infer(frame[c][i]);end=time.perf_counter()-start;q.complete(c,i)
                        # Retained result is available when its geometric output is on CPU, not after offline validation.
                        rows.append(dict(c=c,i=i,g=g.tolist(),sha=hashlib.sha256(b.tobytes()+g.astype('<i8').tobytes()).hexdigest(),cut=t,end=end))
                    assert len(rows)+q.drops==len(events);put(path,dict(sc=sc,rate=h,repeat=r,method=k,drop=q.drops,trace=rows))
                print('group',r,sc,h,flush=True)
    digest=hashlib.sha256()
    for sc in range(2):
        for h in (5,35):
            for r in range(2):
                for k in 'FNQA':digest.update(hashlib.sha256(dst(sc,h,r,k).read_bytes()).digest())
    put(STORE/'seal.json',dict(trials=digest.hexdigest(),weights=WEIGHTS['Y'][1],input=DIGEST,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),code={n:sha((HERE/n).read_bytes()) for n in ('PROTOCOL_ko.md','bench_queue.py','scheduler.py')}));print('SEALED',digest.hexdigest(),flush=True)
if __name__=='__main__':main()
