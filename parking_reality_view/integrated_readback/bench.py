"""IRB01: buffered compressed inputs through canonical packets; no live camera, download or telemetry."""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingIntegratedReadback20261218/ultralytics'))
sys.path[:0]=[str(ROOT/'sparse_readback'),str(ROOT/'observation_map')]
from infer import Capture,decode,YOLO,torch,ultralytics,np,cv2
from ultralytics.models.yolo.segment.predict import SegmentationPredictor
from io_public import SRC,LAB,sha,canonical,put,group,inventory
from data import WEIGHTS,fixed,RAW,pack,fetch,save
from design import choose,order,packet
from time import perf_counter,process_time
import hashlib,json
STORE=Path(os.environ.get('IRB01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingIntegratedReadback20261218'))
class Switch(Capture):
    mode='S'
    def construct_result(self,*a):
        return SegmentationPredictor.construct_result(self,*a) if self.mode=='S' else Capture.construct_result(self,*a)
def inventory_set(rows):
    pools={k:[] for k in 'cdnu'}
    for i,r in enumerate(rows):
        k='c' if r['source']=='cnr' and group(r)!='cam1' else 'n' if group(r)=='night' else 'd' if group(r)=='day' else 'u' if r['source']=='pk_camera' else None
        if k:pools[k].append((r['pixel'],i))
    return choose(pools)
@torch.inference_mode()
def main():
    torch.manual_seed(0);torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;cv2.setNumThreads(1)
    model=YOLO(str(fixed(*WEIGHTS['Y'])));model.model.end2end=True
    assert model.model.yaml.get('end2end') is True and [model.names[j] for j in (2,3,5,7)]==['car','motorcycle','bus','truck']
    def run(pic,k):
        src=cv2.imdecode(np.frombuffer(pic,np.uint8),cv2.IMREAD_COLOR);assert src is not None
        if model.predictor is not None:model.predictor.mode=k
        ret=model.predict(src,predictor=Switch,imgsz=960,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0]
        pred=model.predictor;assert isinstance(pred,Switch) and pred.model.fp16 and pred.model.end2end and pred.mode==k
        if k=='S':
            bx=ret.boxes.xyxy.cpu().tolist();ma=[pack(v) for v in ret.masks.data.byte().cpu().numpy()] if bx else []
        else:
            raw=pred.raw;pred.raw=None;bx=raw[2].cpu().tolist();ma,_=decode(raw,bx,src.shape[:2],k)
        pred.results=None
        return canonical(packet(bx,ma))
    rows=inventory();bund=inventory_set(rows);ids=sorted({j for _,a in bund for j in a});assert len(ids)==120
    pix={};ref={};masks={}
    with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as fh:
        for i in ids:
            r=rows[i];f,=fetch(fh,r);fh.seek(r['offset']);pix[i]=fh.read(r['length']);assert sha(pix[i])==r['sha']
            a=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());assert a['pixel']==r['pixel'] and a['index']==i
            m=a['out'];ref[i]=sha(canonical({'boxes':m['boxes']['Y'],'masks':m['masks']['Y']}));masks[i]=len(m['masks']['Y'])
    ok,synt=cv2.imencode('.png',np.zeros((720,960,3),np.uint8));assert ok
    for k in 'SRG':run(synt.tobytes(),k)
    for i in bund[0][1]:
        for k in 'SRG':run(pix[i],k)
    env=dict(torch=str(torch.__version__),ultralytics=ultralytics.__version__,gpu=torch.cuda.get_device_name(),weights=WEIGHTS['Y'][1],hash_cv=cv2.__version__)
    put(STORE/'env.json',canonical(env));print('RUN',len(ids),len(bund),flush=True)
    for seq,(lab,ix) in enumerate(bund):
        dst=STORE/'records'/f'{seq:03d}.json'
        if dst.exists():continue
        reps=[]
        for r in range(5):
            arms={}
            for k in order(seq,r):
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                st=perf_counter();ct=process_time()
                out=[run(pix[i],k) for i in ix];torch.cuda.synchronize()
                ms=(perf_counter()-st)*1000;cpu=(process_time()-ct)*1000;peak=torch.cuda.max_memory_allocated()
                arms[k]=dict(ms=ms,cpu=cpu,peak=peak,digest=[sha(s) for s in out],size=[len(s) for s in out]);del out
            reps.append(arms)
        save(dst,dict(lab=lab,ids=ix,ref=[ref[i] for i in ix],masks=[masks[i] for i in ix],reps=reps))
        if (seq+1)%10==0:print('bundles',seq+1,'of',len(bund),flush=True)
    hp=hashlib.sha256()
    for seq in range(60):hp.update(hashlib.sha256((STORE/'records'/f'{seq:03d}.json').read_bytes()).digest())
    put(STORE/'seal.json',canonical(dict(data=hp.hexdigest(),code={q:sha((HERE/q).read_bytes()) for q in ('PROTOCOL_ko.md','bench.py','design.py')},env=env)))
    print('SEALED',hp.hexdigest(),flush=True)
if __name__=='__main__':main()
