"""Offline pixel-to-evidence evaluator. All per-frame data stays outside git. No reference labels imported."""
from pathlib import Path
from collections import Counter
import os,sys,json,time,hashlib,importlib.util
P=Path(__file__).resolve().parent;ROOT=P.parent
HOME=Path(os.environ['LOCALAPPDATA']);OUT=HOME/'ParkingIntegratedObserverIEO01';OUT.mkdir(exist_ok=True)
if OUT.is_relative_to(ROOT):raise ValueError('private cache inside repository')
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',ULTRALYTICS_HUB='false',HF_HUB_OFFLINE='1',DO_NOT_TRACK='1')
def offline(event,args):
    if event=='socket.connect':raise PermissionError('offline inference')
sys.addaudithook(offline)
from engine import Panel,joint
sys.path[:0]=[str(ROOT/'sparse_readback'),str(ROOT/'observation_map')]
from infer import Capture,decode,YOLO,torch,np,cv2
from data import WEIGHTS,fixed
import psutil,ultralytics
from time import perf_counter as clock
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):p.write_text(json.dumps(x,allow_nan=False,separators=(',',':')),encoding='utf8')
def pcts(data):return {str(n):round(float(np.percentile(data,n)),4) for n in [50,95,99]}
@torch.inference_mode()
def main():
    torch.manual_seed(0);torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=False
    model=YOLO(str(fixed(*WEIGHTS['Y'])));model.model.end2end=True
    def forward(frame,compare=False):
        start=clock()
        ret=model.predict(frame,predictor=Capture,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0]
        pred=model.predictor;assert pred.model.fp16 and pred.model.end2end
        raw=pred.raw;pred.raw=None
        rows=ret.boxes.data.cpu().tolist();bx=[i[:4] for i in rows];pred.results=None;torch.cuda.synchronize()
        inf=(clock()-start)*1000;st=clock()
        masks,nbytes=decode(raw,bx,frame.shape[:2],'G');torch.cuda.synchronize();rd=(clock()-st)*1000
        if compare:
            native,b=decode(raw,bx,frame.shape[:2],'F');assert native==masks
        return rows,dict(ms_inference=inf,ms_masks=rd,roi_bytes=nbytes,dense_equivalent_bytes=int(len(bx)*frame.shape[0]*frame.shape[1]),masks=len(masks),nonempty=sum(m[2]*m[3]>0 for m in masks),parity_checked=len(masks) if compare else 0)
    forward(np.zeros((486,864,3),np.uint8));torch.cuda.reset_peak_memory_stats()
    cameras=('top_left','bottom_left','bottom_right');readers=[cv2.VideoCapture(str(HOME/'ParkingHumanValidation'/'media'/(c+'.mp4'))) for c in cameras]
    assert all(c.isOpened() and c.get(cv2.CAP_PROP_FPS)==2 and round(c.get(cv2.CAP_PROP_FRAME_COUNT))==2461 for c in readers)
    panels=[Panel() for _ in cameras];stats=Counter();times={k:[] for k in ('decode','infer','masks','engine','bundle')};anchors=[];ticks=[];proc=psutil.Process()
    for t in range(2461):
        start=clock();states=[];counts=[];stamps=[];tick=[]
        for j,(c,engine) in enumerate(zip(readers,panels)):
            s=clock();ok,frame=c.read();dt=(clock()-s)*1000;assert ok and frame.shape==(486,864,3)
            pos=c.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not np.isfinite(pos) or abs(pos-t*.5)>.06:raise ValueError('presentation clock mismatch')
            stamps.append(pos);rows,M=forward(frame,False)
            s=clock();out=engine.step(t/2,rows,frame.shape[:2]);et=(clock()-s)*1000;states.append(out['state']);counts.append(out['detections'])
            times['decode'].append(dt);times['infer'].append(M.pop('ms_inference'));times['masks'].append(M.pop('ms_masks'));times['engine'].append(et);stats.update(M);tick.append(len(rows))
        coherence=joint([round(s*2) for s in stamps],states);stats['joint_'+coherence]+=1;times['bundle'].append((clock()-start)*1000)
        ticks.append(tick)
        if t%20==0:anchors.append(counts)
        if t%400==0:print('site',t,flush=True)
    for c in readers:c.release()
    site=dict(panels=[e.summary() for e in panels],stream=dict(stats),timing={k:pcts(v) for k,v in times.items()},timing_n={k:len(v) for k,v in times.items()},elapsed_processing_s=sum(times['bundle'])/1000,peak_alloc_B=torch.cuda.max_memory_allocated(),peak_reserved_B=torch.cuda.max_memory_reserved(),peak_wset_B=proc.memory_info().peak_wset,versions=dict(torch=str(torch.__version__),vision=ultralytics.__version__,opencv=cv2.__version__,device=torch.cuda.get_device_name(),precision='FP16',tools={k:bool(importlib.util.find_spec(k)) for k in ('onnx','onnxruntime','tensorrt','torch_tensorrt','onnxscript')}))
    dump(OUT/'private-site.json',dict(site=site,anchors=anchors,ticks=ticks))
    # Public held-out source for module regression; only archive keys (not boxes/scores) select fixed inputs.
    store=HOME/'ParkingDetectorQuality';T=HOME/'ParkingTriwindowWitnessTWW01'/'predictions.json';assert sha(T)=='0202b171932fd2897220086bd2abd960c8aaef044b3ffb3ad9e634a2d399d09a'
    keys={r['key'] for r in read(T)['epfl']};meta=[r for r in read(store/'public-private.json') if r['source']=='epfl' and r['key'] in keys];assert len(meta)==126
    pub=[];pc=Counter();streams={}
    with (store/'public-private.bin').open('rb') as f:
        for r in sorted(meta,key=lambda r:tuple(map(int,r['key'].split('/')))):
            cam,idx=map(int,r['key'].split('/'));f.seek(r['offset']);raw=f.read(r['length']);assert hashlib.sha256(raw).hexdigest()==r['sha'];frame=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
            rows,m=forward(frame,True);pc.update({k:v for k,v in m.items() if not k.startswith('ms')});engine=streams.setdefault(cam,Panel())
            # Source has a separate temporal grid. Don't invent seconds or use it to certify identities.
            out=engine.step(idx,rows,frame.shape[:2]);pub.append(dict(key=r['key'],boxes=[z[:4] for z in rows],state=out['state']))
    dest=OUT/'private-public.json';dump(dest,dict(rows=pub,mask=dict(pc)));dump(OUT/'seal.json',dict(site=sha(OUT/'private-site.json'),public=sha(dest),code={n:sha(P/n) for n in ('field.py','engine.py','protocol.md')}))
    print('sealed',sha(OUT/'seal.json'),flush=True)
if __name__=='__main__':main()

