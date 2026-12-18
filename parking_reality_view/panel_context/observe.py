from pathlib import Path
import os
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false',YOLO_CONFIG_DIR=str(Path(os.environ['LOCALAPPDATA'])/'ParkingPanelContext20261218/ultralytics'))
from px_io import *
from layout import *
import torch,ultralytics
from ultralytics import YOLO
@torch.inference_mode()
def main():
 torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and str(torch.__version__)=='2.11.0+cu128' and ultralytics.__version__=='8.4.191';net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;rows,gp=split();s=[]
 def detect(x):
    n=x.shape[0];assert n==x.shape[1] and n in (480,960);z=net.predict(x,imgsz=n,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=False,verbose=False,save=False,retina_masks=True,nms=False)[0];assert net.predictor.model.fp16;return z.boxes.xyxy.cpu().numpy().astype(float).reshape(-1,4)
 with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
    for j,idx in enumerate(gp):
        file=ST/(str(j)+'.json');ids=[rows[i]['pixel'] for i in idx]
        if not file.exists():
            ims=[next(fetch(f,rows[i])) for i in idx];tiles,g=zip(*(fit(im,480) for im in ims));alts=[fit(next(fetch(f,rows[i])),480)[0] for i in gp[(j+3)%len(gp)]];base=grid(tiles);m=detect(base);res=[]
            for k,im in enumerate(ims):
                img,meta=fit(im,960);x,y=corner(k);single=grid([t if u==k else None for u,t in enumerate(tiles)]);other=grid([tiles[k] if u==k else z for u,z in enumerate(alts)]);assert np.array_equal(single[y:y+480,x:x+480],tiles[k]) and np.array_equal(other[y:y+480,x:x+480],base[y:y+480,x:x+480]);assert not np.array_equal(base,other)
                z=dict(O=recover(detect(img),meta,(0,0)),S=recover(detect(tiles[k]),g[k],(0,0)),P=recover(detect(single),g[k],(x,y)),M=recover(m,g[k],(x,y)),A=recover(detect(other),g[k],(x,y)));res.append({a:b.tolist() for a,b in z.items()})
            put(file,canonical(dict(ids=ids,panels=res,calls=13)))
        b=file.read_bytes();assert json.loads(b)['ids']==ids;s.append(sha(b))
        if j%6==5:print('sealed',j+1,'triples',flush=True)
 put(ST/'seal.json',canonical(dict(packets=s,engine=[str(torch.__version__),ultralytics.__version__,torch.cuda.get_device_name(),WEIGHTS['Y'][1]],code={n:sha((P/n).read_bytes()) for n in ('PROTOCOL_ko.md','layout.py','px_io.py','observe.py')})))
if __name__=='__main__':main()

