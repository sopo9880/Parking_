from pathlib import Path
import sys,os,hashlib,json,importlib.util
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/gallery-history-cover';S=Path(os.environ['LOCALAPPDATA'])/'ParkingGalleryHistoryCover01';B=R/'backbone_view_groups';sys.path.insert(0,str(B));spec=importlib.util.spec_from_file_location('bvg_original',B/'study.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
from data import META
from cover import *
import cv2
def rd(f):return json.loads(f.read_bytes())
def sh(b):return hashlib.sha256(b).hexdigest()
def wr(f,d):
 b=(json.dumps(d,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();f.parent.mkdir(parents=True,exist_ok=True)
 if f.exists():assert f.read_bytes()==b
 else:f.write_bytes(b)
 return sh(b)
def code():return {n:sh((P/n).read_bytes())for n in ('cover.py','run.py')}
def freeze():
 cv2.setNumThreads(1);read=old.model();f=S.parent/'ParkingCameraTripletReplication01/inventory.json';assert sh(f.read_bytes())==rd(R/'reports/camera-triplet-replication/inventory.json')['h'];src=rd(f)['groups'];feat={};period={};banks=((1,2,3),(4,5,6),(7,8,9));public=0
 for g in src:
    for it,t in zip(g['items'],g['t'],strict=True):
       c=it['cam'];path=META/it['file'];raw=path.read_bytes();assert sh(raw)==it['h'];im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR);assert sh(im)==it['p'];feat.setdefault(c,[]).append(read(im)[1]);period.setdefault(c,[]).append(t);public+=1
 assert public==216 and all(len(v)==24 and a==sorted(a) for v,a in zip(feat.values(),period.values()));common=sum(len(set(t//86400 for t in a[:12])&set(t//86400 for t in a[12:])) for a in period.values())
 folder,rows=old.source('site');rows=sorted([r for r in rows if r['tick'] is not None and not r['review_key']],key=lambda r:r['tick']);assert len(rows)==124;idx=np.r_[np.linspace(0,61,12).astype(int),np.linspace(62,123,12).astype(int)];fids=['p','q','r']
 with folder.open('rb') as fp:
    for j in idx:
       row=rows[j]
       for k,im in enumerate(old.fetch(fp,row)):feat.setdefault(fids[k],[]).append(read(im)[1])
 sel={c:selection(v[:12])for c,v in feat.items()};tau=rd(R/'reports/backbone-view-groups/seal.json')['calibration']['P'];out=[]
 for s,bank,other in [('public',v,banks[(i+1)%3]) for i,v in enumerate(banks)]+[('field',tuple(c for c in fids if c!=drop),(drop,))for drop in fids]:
    trs=[];pred={a:[]for a in ARMS};marg={a:[]for a in ARMS}
    for c in tuple(bank)+tuple(other):
       for v in feat[c][12:]:
          trs.append(bank.index(c)if c in bank else -1)
          for a in ARMS:
             known=[np.stack([feat[k][z]for z in sel[k][a]])for k in bank];pred[a].append(classify(known,v,tau));marg[a].append([float(distances([v],ks).min())for ks in known])
    out.append(dict(s=s,tr=trs,pred=pred,dist=marg))
 h=wr(S/'predictions.json',out);wr(O/'seal.json',dict(hash=h,code=code(),t=tau,public=216,field=72,galleries=6,trials_per_camera=220,cameras=12,history_test_common_camera_days=common))
def score():
 se=rd(O/'seal.json');assert se['code']==code()and sh((S/'predictions.json').read_bytes())==se['hash'];rows=[]
 for r in rd(S/'predictions.json'):
    ms={}
    for a,y in r['pred'].items():
       for dec,ds in zip(y,r['dist'][a],strict=True):
          v=min(ds);other=sorted(ds)[1];assert dec==(ds.index(v)if v<=se['t'] and other-v>=1e-12 else -1)
       q=counts(y,r['tr']);t=np.array(r['tr']);z=np.array(y);assert q['correct']==int(((t>=0)&(t==z)).sum())and q['bad']==int(((t<0)&(z>=0)).sum());ms[a]=q
    rows.append(dict(s=r['s'],m=ms))
 d=dict(rows=rows,code=code());q=summary(rows);wr(O/'measurements.json',d);wr(O/'summary.json',q);print(q,flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()

