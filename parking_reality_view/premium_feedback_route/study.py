from pathlib import Path
import sys,json,os,hashlib
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent;ROOT=P.parent;OUT=ROOT/'reports/premium-feedback-route';ST=Path(os.environ['LOCALAPPDATA'])/'ParkingPremiumFeedbackRoute01';SRC=ST.parent/'ParkingCameraTripletReplication01';PRIOR=ROOT/'reports/camera-triplet-replication'
sys.path.insert(0,str(ROOT/'vehicle_masks'));from data import META,np,cv2,WEIGHTS,fixed;from registry import meta_doc,meta_paths
sys.path.insert(0,str(ROOT/'batch_isolation'));from bis_match import matches
sys.path.insert(0,str(ROOT/'mirror_compute'));from mirror import match
from policy import choose,replay,calc
os.environ.update(YOLO_CONFIG_DIR=str(ST/'ultralytics'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false')
def sh(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def wr(p,x):
 b=(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
 return sh(b)
def code():return {n:sh((P/n).read_bytes())for n in ('study.py','policy.py')}
def source():
 s=read(SRC/'seal.json');i=read(SRC/'inventory.json');z=read(PRIOR/'seal.json');assert sh((SRC/'seal.json').read_bytes())==z['h'] and sh((SRC/'inventory.json').read_bytes())==z['inventory'] and len(i['groups'])==72;return s,i
def freeze():
 import torch,ultralytics
 from ultralytics import YOLO
 s,i=source();torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available()and torch.__version__=='2.11.0+cu128'and ultralytics.__version__=='8.4.191';net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True
 docs=[];files=[];streams=defaultdict(list)
 for n,g in enumerate(i['groups']):
    f=SRC/'pred'/f'{n}.json';assert sh(f.read_bytes())==s['records'][n];v=read(f);st=ST/'pack'/f'{n}.json';assert v['keys']==[it['p']for it in g['items']]
    if not st.exists():
       lo=v['arms']['O'];hi=[];gain=[];nov=[]
       for j,it in enumerate(g['items']):
          if j==v['k']:h=v['arms']['S'][j]
          else:
             b=(META/it['file']).read_bytes();assert sh(b)==it['h'];im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR);assert sh(im)==it['p']
             with torch.inference_mode():det=net.predict(im,imgsz=1344,conf=.25,iou=.6,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0]
             assert net.predictor.model.fp16;h=det.boxes.xyxy.cpu().numpy().astype(float).tolist()
          hi.append(h);gain.append(len(h)-len(lo[j]));ab=np.asarray(lo[j],float).reshape(-1,4);cc=np.asarray(h,float).reshape(-1,4);m=len(matches(ab,cc,.5));assert m==len(match(ab,cc,.5));nov.append(len(h)-m)
       wr(st,dict(code=code(),src=s['records'][n],high=hi,d=gain,u=nov,legacy=v['k']))
    h=sh(st.read_bytes());q=read(st);assert q['src']==s['records'][n]and q['code']==code();files.append(h);docs.append(q);streams[g['g']].append(n)
 routes={a:[None]*72 for a in 'RSDU'}
 for k,idx in streams.items():
    assert len(idx)==24
    for a in 'RDU':
       z=[docs[n]['u' if a=='U'else 'd']for n in idx];actions=replay(z,a);counts=[0,0,0];gain=[0,0,0];hidden=[]
       for t,j in enumerate(actions):
          assert choose(t,counts,gain,a)==j;row=[999999+v for v in range(3)];row[j]=z[t][j];hidden.append(row);counts[j]+=1;gain[j]+=z[t][j];routes[a][idx[t]]=j
       assert replay(hidden,a)==actions
    for n in idx:routes['S'][n]=docs[n]['legacy']
 zr=wr(ST/'routes.json',routes);seal=dict(code=code(),files=files,routes=zr,prior=sh((SRC/'seal.json').read_bytes()));hh=wr(ST/'seal.json',seal);wr(OUT/'seal.json',dict(code=code(),seal=hh,prior=seal['prior'],observations=216,new_high=144,old_high=72,routes=zr));print('actions sealed for',len(files),'bundles',flush=True)
def score():
 s,i=source();seal=read(ST/'seal.json');routes=read(ST/'routes.json');assert sh((ST/'seal.json').read_bytes())==read(OUT/'seal.json')['seal'] and sh((ST/'routes.json').read_bytes())==seal['routes'] and seal['code']==code()
 from geometry import boxes_xyxy,allowed
 images={};an={}
 for cam,p in enumerate(meta_paths()[:9],1):
    d=meta_doc(p);images[cam]={r['id']:r for r in d['images']};an[cam]=defaultdict(list)
    for v in d['annotations']:an[cam][v['image_id']].append(v)
 arms='ORSDUQ';by={str(k):{a:Counter(dict(n=0,gt=0,pred=0,t50=0,t75=0,ae=0,joint=0,complete=0))for a in arms}for k in (1,4,7)};votes={str(k):{a:[0]*3 for a in 'RSDUQ'}for k in (1,4,7)};oracle_wins=0
 for n,g in enumerate(i['groups']):
    f=SRC/'pred'/f'{n}.json';st=ST/'pack'/f'{n}.json';assert sh(f.read_bytes())==s['records'][n] and sh(st.read_bytes())==seal['files'][n];old=read(f);rich=read(st);lo=old['arms']['O'];hi=rich['high'];tab=[]
    for j,it in enumerate(g['items']):
       cam,k=it['cam'],it['id'];ann=an[cam][k];assert ann;roi=images[cam][k]['annotationsRectangle'];gt=boxes_xyxy(ann);gt=gt[allowed(gt,roi,False)];slot=[]
       for bb in (lo[j],hi[j]):
          b=np.array(bb,float).reshape(-1,4);b=b[allowed(b,roi,False)];t,u=[len(matches(b,gt,z))for z in (.5,.75)];assert [t,u]==[len(match(b,gt,z))for z in (.5,.75)];slot.append(dict(n=1,gt=len(gt),pred=len(b),t50=t,t75=u,ae=abs(len(gt)-len(b))))
       tab.append(slot)
    local=n%24;order=[(local+h)%3 for h in range(3)];best=min(order,key=lambda j:tab[j][1]['ae']-tab[j][0]['ae']);oracle_wins+=int(tab[best][1]['ae']-tab[best][0]['ae']<tab[old['k']][1]['ae']-tab[old['k']][0]['ae']);group=str(g['g'])
    for a in arms:
       k=best if a=='Q' else -1 if a=='O'else routes[a][n]
       if k!=-1:votes[group][a][k]+=1
       vals=[m[int(j==k)]for j,m in enumerate(tab)];out=by[group][a]
       for v in vals:out.update(v)
       out.update(joint=int(all(x['ae']==0 for x in vals)),complete=int(all(x['ae']==0 and x['gt']==x['t50']for x in vals)))
 d=dict(by=by,votes=votes,better_oracle=oracle_wins,code=code());q=calc(d);prior=read(PRIOR/'summary.json')['total']
 for a in 'OS':
    for k in ('gt','pred','t50','t75','joint','complete','ae','f50','f75'):assert q['total'][a][k]==prior[a][k]
 wr(OUT/'measurements.json',d);wr(OUT/'summary.json',q);print('gates',q['criteria'],'ae',{a:v['ae']for a,v in q['total'].items()},'oracle better',oracle_wins)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()

