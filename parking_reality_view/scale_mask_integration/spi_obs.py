from pathlib import Path
import hashlib,os,json,sys
P=Path(__file__).resolve().parent;ROOT=P.parent;OUT=ROOT/'reports/scale-mask-integration';BASE=Path(os.environ['LOCALAPPDATA']);ST=BASE/'ParkingScaleMaskIntegration01'
sys.path.insert(0,str(ROOT/'field_duplicate_envelope'));import fd_obs as fd
from fd_obs import np,cv2,sha,put,fetch,source,sample,fixed,WEIGHTS,decide
sys.path.insert(0,str(ROOT/'panel_resolution_choice'));import freeze as pr
from bridge import read,picture_list
from spi_stats import mix,ARMS
os.environ['YOLO_CONFIG_DIR']=str(ST/'ultralytics')
def code():return {n:sha((P/n).read_bytes()) for n in ('spi_stats.py','spi_obs.py','spi_score.py')}
def checked(f,h):
 b=f.read_bytes();assert sha(b)==h;return json.loads(b)
def main():
 import torch,ultralytics
 from ultralytics import YOLO
 sc=code();routes=checked(pr.ST/'routes.json',json.loads((pr.ST/'seal.json').read_bytes())['routes']);assert all(sha((pr.P/n).read_bytes())==v for n,v in json.loads((pr.ST/'seal.json').read_bytes())['code'].items())
 sf=checked(fd.ST/'seal.json',json.loads((fd.OUT/'seal.json').read_bytes())['seal']);guard=sha((ROOT/'mask_duplicate_guard/mdg.py').read_bytes());assert guard==sf['guard'];ss=json.loads((pr.SST/'seal.json').read_bytes());sm=json.loads((pr.MRC/'seal.json').read_bytes())
 deps=[sha((z/'seal.json').read_bytes())for z in (pr.ST,fd.ST,pr.SST,pr.MRC)]+[guard]
 torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and torch.__version__=='2.11.0+cu128' and ultralytics.__version__=='8.4.191'
 net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True
 @torch.inference_mode()
 def det(im,size):
    v=net.predict(im,imgsz=size,conf=.25,iou=.6,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0];assert net.predictor.model.fp16
    box=v.boxes.xyxy.cpu().numpy().astype(float);m=v.masks.data.cpu().numpy().astype(bool) if v.masks is not None else np.empty((0,*im.shape[:2]),bool);assert m.shape==(len(box),*im.shape[:2]);keep,_,_=decide(box,m,v.boxes.conf.cpu().numpy().astype(float));return box.tolist(),box[keep['M']].tolist()
 bin,rows=source('site');ids=sample(rows);gr,rv=pr.arrangements(rows);kmap={i:r['S']for vv,kk in ((gr,'field'),(rv,'review'))for i,r in zip(vv,routes[kk],strict=True)};fh=[];ph=[]
 with bin.open('rb')as f:
    for n,i in enumerate(ids):
       row=rows[i];slot=kmap[i];f0=checked(fd.ST/'private'/f'{i}.json',sf['records'][n]);pre=checked(pr.SST/'predictions'/f'{i}.json',ss['records'][n]);assert f0['px']==pre['pix']==row['pixel'] and f0['arms']['O']==pre['counts']['O'];ff=ST/'private'/f'f{n}.json'
       if not ff.exists():
          im=list(fetch(f,row))[slot];hi,hm=det(im,1344)
          if not row['review_key']:hi,hm=len(hi),len(hm)
          assert pre['counts']['H'][slot]==hi
          put(ff,dict(code=sc,deps=deps,pixel=row['pixel'],k=slot,arms=mix(f0['arms']['O'],f0['arms']['M'],hi,hm,slot)))
       b=ff.read_bytes();v=json.loads(b);assert v['code']==sc and v['deps']==deps and v['k']==slot and v['pixel']==row['pixel'];fh.append(sha(b))
 print('field predictions before evaluation',len(fh),flush=True)
 rr={ds:picture_list(ds)for ds in ('pucpr','ufpr04')}
 for t,g in enumerate(pr.bundles()):
    slot=routes['public'][t]['S'];ff=ST/'private'/f'p{t}.json'
    if not ff.exists():
       lo=[];mg=[];keys=[]
       for k,(ds,j)in enumerate(g):
          old=checked(pr.MRC/ds/(str(j)+'.json'),sm['records'][ds][j]);r=rr[ds][(2*j+1)*len(rr[ds])//192];_,px,im=read(r);assert old['key']==r['id'] and px==old['pixel'];orig,m=det(im,960);assert orig==old['box']['O'];lo.append(orig);mg.append(m);keys.append(r['id'])
          if k==slot:hi,hm=det(im,1344);assert hi==old['box']['H']
       put(ff,dict(code=sc,deps=deps,k=slot,keys=keys,arms=mix(lo,mg,hi,hm,slot)))
    b=ff.read_bytes();v=json.loads(b);assert v['code']==sc and v['deps']==deps and v['k']==slot;ph.append(sha(b))
 assert (len(fh),len(ph))==(136,64);put(ST/'seal.json',dict(code=sc,deps=deps,field=fh,public=ph));put(OUT/'seal.json',dict(code=sc,deps=deps,seal=sha((ST/'seal.json').read_bytes()),field=136,public_groups=64,public_photos=192,new_forwards=392));print('SPI01 new field/public decisions sealed',flush=True)
if __name__=='__main__':main()

