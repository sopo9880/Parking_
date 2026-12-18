from pathlib import Path
import os,sys,hashlib,json,tarfile,datetime
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent;ROOT=P.parent;OUT=ROOT/'reports/camera-triplet-replication';ST=Path(os.environ['LOCALAPPDATA'])/'ParkingCameraTripletReplication01'
os.environ.update(YOLO_CONFIG_DIR=str(ST/'ultralytics'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false')
sys.path.insert(0,str(ROOT/'vehicle_masks'));from data import source,META,fixed,WEIGHTS,cv2,np
from registry import meta_paths,meta_doc
sys.path.insert(0,str(ROOT/'panel_resolution_choice'));from route import choose
sys.path.insert(0,str(ROOT/'scale_mask_integration'));from spi_stats import mix
sys.path.insert(0,str(ROOT/'mask_duplicate_guard'));from mdg import decide
from trip import triplets,sample,calc
def sh(b):return hashlib.sha256(b).hexdigest()
def wr(p,v):
 b=(json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
 return sh(b)
def rd(p):return json.loads(p.read_bytes())
def code():return {n:sh((P/n).read_bytes())for n in ('study.py','trip.py')}
def metadata(path):
 with tarfile.open(path)as z:
    f,=[m for m in z if m.isfile()and m.name.endswith('.json')];s=z.extractfile(f).read().decode();a,_=json.JSONDecoder().raw_decode(s[s.index('[',s.index('"images"')):])
 return a
def decode(path):
 b=path.read_bytes();im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR);assert im is not None;return sh(b),sh(im),im
def inventory():
 _,vm=source('public');old={r['sha']for r in vm if r['source']=='cnr'};pix={r['pixel']for r in vm if r['source']=='cnr'};src={};ex_b=ex_p=0
 for cam,path in enumerate(meta_paths()[:9],1):
    tbl={}
    for r in metadata(path):
       pf=META/r['file_name'];raw=pf.read_bytes();h=sh(raw)
       if h in old:ex_b+=1;continue
       im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR);p=sh(im)
       if p in pix:ex_p+=1;continue
       t=int((datetime.datetime(*r['date'],*r['time'])-datetime.datetime(2015,1,1)).total_seconds());assert t not in tbl;tbl[t]=dict(file=r['file_name'],id=r['id'],h=h,p=p,cam=cam)
    src[cam]=tbl
 groups=[];elig=[];eq=[];span=[];seen=set()
 for a in (1,4,7):
    ss=[src[a+i]for i in range(3)];v=triplets([sorted(x)for x in ss]);v0=sample(v);elig.append(len(v));eq.append(sum(max(tr)==min(tr)for tr in v0));span.append([sum(max(tr)-min(tr)==d for tr in v0)for d in (0,60,120)])
    for tt in v0:
       items=[x[t]for x,t in zip(ss,tt)];assert all(i['p']not in seen for i in items)and len({i['p']for i in items})==3;seen.update(i['p']for i in items);groups.append(dict(t=tt,items=items,g=a))
 assert sum(len(v)for v in span)==9 and len(groups)>=54 and sum(map(sum,span))==len(groups);z=dict(groups=groups,eligible=elig,equal=eq,span=span,ex_b=ex_b,ex_p=ex_p,code=code());h=wr(ST/'inventory.json',z);wr(OUT/'inventory.json',dict(groups=len(groups),eligible=elig,equal=eq,span=span,excluded_bytes=ex_b,excluded_pixels=ex_p,h=h,code=code()));print('fixed public triples',len(groups),elig,span)
def infer():
 import torch,ultralytics
 from ultralytics import YOLO
 u=rd(ST/'inventory.json');assert sh((ST/'inventory.json').read_bytes())==rd(OUT/'inventory.json')['h'] and u['code']==code()
 cv2.setNumThreads(1);torch.set_num_threads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available() and torch.__version__=='2.11.0+cu128' and ultralytics.__version__=='8.4.191';net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True
 def get(im,size):
    with torch.inference_mode():v=net.predict(im,imgsz=size,conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0]
    assert net.predictor.model.fp16;box=v.boxes.xyxy.cpu().numpy().astype(float);ms=v.masks.data.cpu().numpy().astype(bool)if v.masks is not None else np.empty((0,*im.shape[:2]),bool);assert ms.shape==(len(box),*im.shape[:2]);ok,_,_=decide(box,ms,v.boxes.conf.cpu().numpy().astype(float));return box.tolist(),box[ok['M']].tolist()
 out=[];serial=Counter()
 for n,g in enumerate(u['groups']):
    f=ST/'pred'/f'{n}.json';idx=serial[g['g']];serial[g['g']]+=1
    if not f.exists():
       ims=[];lo=[];m=[]
       for it in g['items']:
          h,p,im=decode(META/it['file']);assert p==it['p'] and h==it['h'];ims.append(im);v,w=get(im,960);lo.append(v);m.append(w)
       k=choose(lo,[im.shape[1::-1]for im in ims],idx)['S'];hi,hm=get(ims[k],1344);wr(f,dict(code=code(),keys=[it['p']for it in g['items']],k=k,arms=mix(lo,m,hi,hm,k)))
    z=rd(f);assert z['code']==code() and z['keys']==[it['p']for it in g['items']];out.append(sh(f.read_bytes()))
 seal=dict(records=out,code=code(),inventory=sh((ST/'inventory.json').read_bytes()),engine=[torch.__version__,ultralytics.__version__,WEIGHTS['Y'][1]],rules=[sh((ROOT/n).read_bytes()) for n in ('panel_resolution_choice/route.py','mask_duplicate_guard/mdg.py','scale_mask_integration/spi_stats.py')]);h=wr(ST/'seal.json',seal);wr(OUT/'seal.json',dict(code=code(),h=h,inventory=seal['inventory'],groups=len(out),engine=seal['engine'],rules=seal['rules']));print('sealed four calls per group',len(out),flush=True)
def score():
 u=rd(ST/'inventory.json');s=rd(ST/'seal.json');assert s['code']==code() and sh((ST/'seal.json').read_bytes())==rd(OUT/'seal.json')['h'] and s['inventory']==sh((ST/'inventory.json').read_bytes())
 from geometry import boxes_xyxy,allowed
 sys.path.insert(0,str(ROOT/'mirror_compute'));from mirror import match
 sys.path.insert(0,str(ROOT/'batch_isolation'));from bis_match import matches
 refs={};imgs={};arms='OMSJX';z={str(k):{a:Counter(dict(n=0,gt=0,pred=0,t50=0,t75=0,ae=0,exact=0,eligible=0,joint=0,complete=0))for a in arms}for k in (1,4,7)}
 for cam,pp in enumerate(meta_paths()[:9],1):
    v=meta_doc(pp);imgs[cam]={it['id']:it for it in v['images']};refs[cam]=defaultdict(list)
    for x in v['annotations']:refs[cam][x['image_id']].append(x)
 lost=0
 for n,(g,h)in enumerate(zip(u['groups'],s['records'],strict=True)):
    f=ST/'pred'/f'{n}.json';assert sh(f.read_bytes())==h;r=rd(f);zz=z[str(g['g'])];hits={a:[]for a in arms}
    for j,it in enumerate(g['items']):
       cam=it['cam'];key=it['id'];ann=refs[cam][key]
       if not ann:lost+=1;continue
       zone=imgs[cam][key]['annotationsRectangle'];gt=boxes_xyxy(ann);gt=gt[allowed(gt,zone,False)]
       for a in arms:
          b=np.array(r['arms'][a][j],float).reshape(-1,4);b=b[allowed(b,zone,False)];t,u75=[len(match(b,gt,t))for t in (.5,.75)];assert [t,u75]==[len(matches(b,gt,v))for v in (.5,.75)];ae=abs(len(b)-len(gt));zz[a].update(n=1,gt=len(gt),pred=len(b),t50=t,t75=u75,ae=ae,exact=int(ae==0));hits[a].append((ae,len(gt)-t))
    for a in arms:
       w=hits[a]
       if len(w)==3:zz[a].update(eligible=1,joint=int(all(k==0 for k,m in w)),complete=int(all(k==m==0 for k,m in w)))
 d=dict(code=code(),groups=z,missing=lost,triples=len(u['groups']));q=calc(d);wr(OUT/'measurements.json',d);wr(OUT/'summary.json',q);print('criteria',q['criteria'],'X',q['total']['X'],'S',q['total']['S'],flush=True)
if __name__=='__main__':{'inventory':inventory,'infer':infer,'score':score}[sys.argv[1]]()

