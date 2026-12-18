from pathlib import Path
import os,sys,hashlib,json,itertools
from collections import defaultdict
os.environ.setdefault('YOLO_OFFLINE','true');P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/backbone-view-groups';S=Path(os.environ['LOCALAPPDATA'])/'ParkingBackboneViewGroups01';sys.path.insert(0,str(R/'view_discovery'))
from observe import pack,pair
from data import source,fetch,fixed,WEIGHTS
from blind import *
import cv2
def sh(b):return hashlib.sha256(b).hexdigest()
def rd(f):return json.loads(f.read_bytes())
def wr(f,d):
 b=(json.dumps(d,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(',',':'))+'\n').encode();f.parent.mkdir(parents=True,exist_ok=True)
 if f.exists():assert f.read_bytes()==b
 else:f.write_bytes(b)
 return sh(b)
def code():return {n:sh((P/n).read_bytes())for n in ('blind.py','study.py')}
def model():
 import torch
 from ultralytics import YOLO
 net=YOLO(str(fixed(*WEIGHTS['Y']))).model.model[:7].to('cuda').float().eval();assert all(m.f==-1 for m in net)
 def read(im):
    x=cv2.resize(im,(320,192),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    with torch.inference_mode():
       z=net(torch.from_numpy(x).permute(2,0,1).unsqueeze(0).to('cuda',torch.float32)/255.);a=torch.nn.functional.adaptive_avg_pool2d(z,(4,4)).cpu().numpy()[0];g=z.mean((2,3))[0].cpu().numpy()
    # Keep layout by equal-weight L2 normalization of each local feature vector.
    return normal(g),normal(np.concatenate([normal(a[:,j,i]) for j in range(4) for i in range(4)]))
 return read
def freeze():
 cv2.setNumThreads(1);read=model();bp,pr=source('public');bs,sr=source('site');cam=defaultdict(lambda:defaultdict(list))
 for i,r in enumerate(pr):
    if r['source']=='cnr':
       c,day,m=r['key'].split('/');cam[int(c)][day].append((int(m),i))
 bank={};desc={};devcams=(1,4,7)
 with bp.open('rb') as f:
    for c in range(1,10):
       days=sorted(cam[c]);assert len(days)>=8;days=days[:4]if c in devcams else days[-4:];ids=[]
       for day in days:
          vals=sorted(cam[c][day]);assert len(vals)>=3
          for j in np.linspace(1,len(vals)-2,3).astype(int):
             r=pr[vals[j][1]];im,=fetch(f,r);h=r['pixel'];assert h not in desc;g,orb=pack(im);n,p=read(im);desc[h]=(g,orb,n,p);ids.append(h)
       bank['c'+str(c)]=ids
 reg=sorted((r for r in sr if r['tick']is not None and not r['review_key']),key=lambda r:r['tick']);assert len(reg)==124
 with bs.open('rb') as f:
    for i in np.linspace(0,len(reg)-1,12).astype(int):
       r=reg[i]
       for j,im in enumerate(fetch(f,r)):
          h=r['pixel'][j];assert h not in desc;g,orb=pack(im);n,p=read(im);desc[h]=(g,orb,n,p);bank.setdefault('f'+str(j),[]).append(h)
 assert len(desc)==144
 dev=[(h,c)for c in devcams for h in bank['c'+str(c)]];taus={a:threshold(dist([desc[h][idx]for h,c in dev]),[c for h,c in dev])for a,idx in [('L',0),('N',2),('P',3)]};pairs={};cases=[]
 for name,views in [('public_a',['c2','c5','c8','c3']),('public_b',['c3','c6','c9','c2']),('field',['f0','f1','f2','c2'])]:
    for case,nn in [('two',[12,12]),('three',[12]*3),('rare',[12,12,3]),('four',[12]*4)]:
       truth={h:j for j,v in enumerate(nn)for h in (bank[views[j]] if v==12 else[bank[views[j]][i]for i in (1,6,11)])};ids=sorted(truth,key=lambda h:sh(bytes.fromhex(h)));d={a:dist([desc[h][ix]for h in ids])for a,ix in [('L',0),('N',2),('P',3)]}
       ar=np.ones((len(ids),len(ids)));np.fill_diagonal(ar,0)
       for i,j in itertools.combinations(range(len(ids)),2):
          k=tuple(sorted((ids[i],ids[j])))
          if k not in pairs:pairs[k]=pair(desc[k[0]][1],desc[k[1]][1])
          ar[i,j]=ar[j,i]=0 if pairs[k]else 1
       pred={a:groups(d[a],taus[a])for a in ('L','N','P')};pred.update(O=groups(ar,0),H=groups(d['P'],taus['P'],True));cases.append(dict(set=name,case=case,pred=pred,tr=[truth[h]for h in ids]));print(name,case,flush=True)
 h=wr(S/'cases.json',cases);wr(O/'seal.json',dict(hash=h,code=code(),model=WEIGHTS['Y'][1],development=36,review_photos=108,epochs=0,forward_passes=144,calibration=taus))
def score():
 s=rd(O/'seal.json');assert sh((S/'cases.json').read_bytes())==s['hash']and s['code']==code();cases=[]
 for z in rd(S/'cases.json'):
    scores={}
    for a,y in z['pred'].items():
       v=metrics(y,z['tr']);tr=np.array(z['tr']);y=np.array(y);gt=np.triu(tr[:,None]==tr[None,:],1);pr=np.triu((y[:,None]==y[None,:])&(y[:,None]>=0),1);assert int(gt.sum())==v['truth']and int((gt&pr).sum())==v['tp']and int((~gt&pr).sum())==v['fp'];scores[a]=v
    cases.append(dict(set=z['set'],case=z['case'],metrics=scores))
 d=dict(cases=cases,code=code());q=summary(cases);wr(O/'measurements.json',d);wr(O/'summary.json',q);print(q['criteria'],q['groups']['public_bal']['H'],q['groups']['field_bal']['H'],flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()

