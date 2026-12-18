from pathlib import Path
import os,sys,zipfile,json,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingStaleGridHold20261218/ultralytics'))
sys.path[:0]=[str(ROOT/'frame_freshness'),str(ROOT/'vehicle_masks')]
from fresh import source,repr_frame,change,alarms,ARMS
from records import ARCHIVE,DIGEST,source_digest,sha,put,read
from data import fixed,WEIGHTS
from policy import State,grid
from ultralytics import YOLO
import cv2,numpy as np,torch
STORE=Path(os.environ.get('SGH01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingStaleGridHold20261218'));OLD=Path(os.environ.get('FRZ01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingFrameFreshness20261218'))
OUT=ROOT/'reports/stale-grid-hold'
def path(c,b):return STORE/'blocks'/f'{c}-{b:03d}.json'
@torch.inference_mode()
def main():
    torch.manual_seed(0);torch.set_num_threads(1);torch.backends.cudnn.benchmark=False;cv2.setNumThreads(1)
    source_digest();old=read(ROOT/'reports/frame-freshness/seal.json');assert old['training']==sha((OLD/'train.json').read_bytes())
    th=read(OLD/'train.json')['R']['threshold'];net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;assert net.model.yaml.get('end2end') is True
    def infer(p):
        z=net.predict(p,imgsz=960,device=0,batch=1,quantize=16,conf=.25,iou=.6,classes=[2],rect=True,nms=False,retina_masks=True,verbose=False,save=False)[0];assert net.model.names[2]=='car' and net.predictor.model.fp16 and net.predictor.model.end2end
        return grid(z.boxes.xyxy.cpu().numpy(),p.shape[:2])
    hs=hashlib.sha256();tot=0
    with zipfile.ZipFile(ARCHIVE) as fp:
        for c in range(1,6):
            for b in range(123,243,12):
                dst=path(c,b)
                if not dst.exists():
                    imgs=[cv2.imdecode(np.frombuffer(fp.read(f'c{c}/{j:08}.jpg'),np.uint8),cv2.IMREAD_COLOR) for j in range(b,b+12)]
                    known={};out={};oldrec=read(OLD/'blocks'/f'{c}-{b:03d}.json')
                    for arm in ARMS:
                        state=State();armrec=[];prev=small=None;dif=[None]
                        for i in range(12):
                            pic=imgs[source(i,arm)]
                            if arm in 'JQ':
                                ok,by=cv2.imencode('.jpg',pic,[cv2.IMWRITE_JPEG_QUALITY,(62,82,94,73)[i%4]]);assert ok;pic=cv2.imdecode(by,cv2.IMREAD_COLOR)
                            sig=hashlib.sha256(pic).hexdigest()
                            if sig not in known:known[sig]=infer(pic)
                            cnt=known[sig];sm=repr_frame(pic)
                            if prev is not None:dif.append(change(prev,pic,small,sm)['R'])
                            # Past-only state, shared tie order independent of arm and policy.
                            tie=np.random.default_rng(951012+(b*73+c)*37+i).permutation(144)
                            alert=alarms(dif,th)[-1];mask=state.step(cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY),cnt,alert,tie)
                            armrec.append(dict(alert=alert,grid=cnt.tolist(),hold={k:np.flatnonzero(v).tolist() for k,v in mask.items()}))
                            prev,small=pic,sm
                        assert dif==oldrec[arm]['R'];out[arm]=armrec
                    put(dst,dict(arms=out,unique=len(known)))
                hs.update(hashlib.sha256(dst.read_bytes()).digest());tot+=read(dst)['unique']
            print('observed camera',c,'unique inputs',tot,flush=True)
    seal=dict(pred=hs.hexdigest(),unique=tot,weights=WEIGHTS['Y'][1],source=DIGEST,old=old['scores'],code={n:sha((HERE/n).read_bytes()) for n in ('PROTOCOL_ko.md','run_hold.py','policy.py')});put(STORE/'seal.json',seal);print('SEALED',tot,seal['pred'],flush=True)
if __name__=='__main__':main()
