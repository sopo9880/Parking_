from pathlib import Path
import sys,os,time
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'contrast_transfer'))
import predict as prev
from predict import sha,put,SETS,picture_list,read,fixed,WEIGHTS
from mirror import np,flip,combine
import json,cv2
ST=Path(os.environ.get('MRC01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingMirrorCompute20261218'));OUT=ROOT/'reports/mirror-compute'
os.environ.update(YOLO_CONFIG_DIR=str(ST/'ultralytics'))
PRIOR='9a8d0446ad503078640b7ab5e65ce94b19fc72c39cf4d73db9be77c48dc27aff'
def main():
 import torch,ultralytics
 from ultralytics import YOLO
 raw=(prev.ST/'seal.json').read_bytes();assert sha(raw)==PRIOR;old=json.loads(raw)
 for n,h in old['code'].items():assert sha((prev.P/n).read_bytes())==h
 torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and torch.__version__=='2.11.0+cu128' and ultralytics.__version__=='8.4.191'
 net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;sh=[];handle=[]
 def prepare(pred):
    if not handle:handle.append(pred.model.model.register_forward_pre_hook(lambda model,args:sh.append(tuple(map(int,args[0].shape[-2:])))))
 net.add_callback('on_predict_start',prepare)
 @torch.inference_mode()
 def get(im,size):
    n=len(sh);res=net.predict(im,imgsz=size,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];assert net.predictor.model.fp16 and (len(sh)==n+1 or (n==0 and len(sh)==2)) and max(sh[-1])==size,(len(sh),n,sh[-1:]);return res.boxes.xyxy.cpu().numpy().astype(float),sh[-1]
 code={n:sha((P/n).read_bytes()) for n in ('PROTOCOL_ko.md','observe.py','mirror.py')};files={};bench=[]
 for ds in SETS:
    files[ds]=[];rr=picture_list(ds)
    for j,i in enumerate(prev.ids(len(rr))):
        row=rr[i];_,pix,im=read(row);v0=(prev.ST/ds/(str(j)+'.json')).read_bytes();assert sha(v0)==old['packets'][ds][j];v0=json.loads(v0);assert pix==v0['pixel'];f=ST/ds/(str(j)+'.json')
        if not f.exists():
            fl,s1=get(cv2.flip(im,1),960);hi,s2=get(im,1344);out={'O':v0['box']['O'],'F':flip(fl,im.shape[1]).tolist(),'H':hi.tolist()};u,inter=combine(out['O'],out['F']);out.update(U=u.tolist(),I=inter.tolist());put(f,dict(key=row['id'],pixel=pix,box=out,shape=[s1,s2],code=code))
        b=f.read_bytes();v=json.loads(b);assert v['pixel']==pix and v['code']==code;files[ds].append(sha(b))
        if j%8==0:bench.append(im)
        if (j+1)%24==0:print(ds,j+1,flush=True)
 def tick(im,a):
    torch.cuda.synchronize();t=time.perf_counter_ns()
    if a=='U':
        o,_=get(im,960);f,_=get(cv2.flip(im,1),960);combine(o,flip(f,im.shape[1]))
    else:get(im,1344)
    torch.cuda.synchronize();return (time.perf_counter_ns()-t)/1e6
 for i in range(3):
    for a in 'UH':tick(bench[i],a)
 times={a:[] for a in 'UH'}
 for i,im in enumerate(bench):
    for a in ('UH' if i%2==0 else 'HU'):times[a].append(tick(im,a))
 assert len(bench)==24;put(ST/'seal.json',dict(records=files,prior=PRIOR,code=code,times=times,engine=old['engine']));print('sealed',flush=True)
if __name__=='__main__':main()
