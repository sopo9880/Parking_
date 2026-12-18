from pathlib import Path
import sys,os,json,hashlib,importlib.util
from collections import defaultdict
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/open-view-enrollment';S=Path(os.environ['LOCALAPPDATA'])/'ParkingOpenViewEnrollment01';B=R/'backbone_view_groups';sys.path.insert(0,str(B))
spec=importlib.util.spec_from_file_location('bvg_original',B/'study.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
import cv2
from enroll import *
def sh(x):return hashlib.sha256(x).hexdigest()
def rd(f):return json.loads(f.read_bytes())
def wr(f,x):
 b=(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();f.parent.mkdir(parents=True,exist_ok=True)
 if f.exists():assert f.read_bytes()==b
 else:f.write_bytes(b)
 return sh(b)
def code():return {n:sh((P/n).read_bytes())for n in ('enroll.py','run.py')}
def aug(im):
 # Geometric translations are applied after resizing, as documented.
 b=cv2.resize(im,(320,192),interpolation=cv2.INTER_AREA);v=b.astype(np.float32)/255
 imgs=[np.rint(255*v**g).astype(np.uint8)for g in (.65,1.55)]
 return imgs+[cv2.warpAffine(z,np.float32([[1,0,dx],[0,1,dy]]),(320,192),borderMode=cv2.BORDER_REFLECT_101)for z,(dx,dy) in zip(imgs,[(8,4),(-8,-4)])]
def freeze():
 cv2.setNumThreads(1);read=old.model();bp,pr=old.source('public');bs,sr=old.source('site');days=defaultdict(lambda:defaultdict(list))
 for i,r in enumerate(pr):
    if r['source']=='cnr':
       c,d,m=r['key'].split('/');days[int(c)][d].append((int(m),i))
 dev=(1,4,7);seta=[2,5,8];setb=[3,6,9];proc={};xs=[];oset=[];hs=set();n=0
 with bp.open('rb')as f:
    for c in range(1,10):
       ds=sorted(days[c]);assert len(ds)>=8 and set(ds[:4]).isdisjoint(ds[-4:]);proc[c]=[]
       for day in ds[:4]:
          rr=sorted(days[c][day]);idx=np.linspace(1,len(rr)-2,3).astype(int)
          for j in idx:
             r=pr[rr[j][1]];assert r['pixel']not in hs;hs.add(r['pixel']);im,=old.fetch(f,r);b=read(im)[1];n+=1
             if c in dev:
                variants=aug(im);v=np.array([float(np.clip(1-read(z)[1]@b,0,2))for z in variants]);n+=4;xs.extend(v[:2]);oset.extend(v)
             else:proc[c].append(b)
 tau=dict(T=old.rd(R/'reports/backbone-view-groups/seal.json')['calibration']['P'],J=float(np.quantile(xs,.95)),Q=float(np.quantile(oset,.95)));assert len(xs)==72 and len(oset)==144
 reg=sorted((r for r in sr if r['tick']is not None and not r['review_key']),key=lambda r:r['tick']);oldidx=set(np.linspace(0,len(reg)-1,12).astype(int));pool=sorted(set(range(len(reg)))-oldidx);idx=[pool[j]for j in np.linspace(0,len(pool)-1,12).astype(int)];assert len(set(idx))==12 and not set(idx)&oldidx;fv=['a','b','c'];proc.update({k:[]for k in fv})
 with bs.open('rb')as f:
    for i in idx:
       r=reg[i]
       for k,im in enumerate(old.fetch(f,r)):
          assert r['pixel'][k]not in hs;hs.add(r['pixel'][k]);proc[fv[k]].append(read(im)[1]);n+=1
 assert len(hs)==144 and n==288
 ex=[]
 for source,known,queries in [('public',seta,seta+setb),('public',setb,seta+setb)]+[('field',[j for j in fv if j!=i],fv)for i in fv]:
    # Only numeric distances and fixed cutoffs enter the decision function.
    gal=np.stack([proc[c][:3]for c in known]);tr=[];out={a:[]for a in ARMS};aux=[]
    for c in queries:
       for v in proc[c][3:]:
          d=np.clip(1-gal@v,0,2);r=predict(d,tau);tr.append(known.index(c)if c in known else -1);aux.append(d.tolist())
          for a in ARMS:out[a].append(r[a])
    ex.append(dict(source=source,pred=out,truth=tr,ds=aux))
 h=wr(S/'observed.json',ex);wr(O/'seal.json',dict(hash=h,code=code(),calibration=tau,feature_forwards=n,calibration_images=36,unique_evaluation_images=108))
def score():
 s=rd(O/'seal.json');assert s['code']==code()and sh((S/'observed.json').read_bytes())==s['hash'];rows=[]
 for z in rd(S/'observed.json'):
    v={};t=np.array(z['truth'])
    for a,yy in z['pred'].items():
       q=counts(yy,z['truth']);y=np.array(yy);assert q['right']==int(((t>=0)&(t==y)).sum())and q['false_accept']==int(((t<0)&(y>=0)).sum())and q['wrong']==int(((t>=0)&(t!=y)&(y>=0)).sum())
       if a=='V':
          th=s['calibration']['Q']
          for d,k in zip(z['ds'],yy):
             valid=[i for i,r in enumerate(d)if sorted(r)[1]<=th];assert k==(valid[0]if len(valid)==1 else -1)
       v[a]=q
    rows.append(dict(source=z['source'],m=v))
 d=dict(code=code(),rows=rows);q=summarize(rows);wr(O/'measurements.json',d);wr(O/'summary.json',q);print(q,flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()

