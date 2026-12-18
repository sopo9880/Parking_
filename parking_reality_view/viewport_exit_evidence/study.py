from pathlib import Path
import os,sys,json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent;OUT=ROOT/'reports/viewport-exit-evidence';BASE=Path(os.environ['LOCALAPPDATA']);ST=BASE/'ParkingViewportExitEvidence01';os.environ.setdefault('MS_STORE',str(BASE/'ParkingMotionSign20261217'))
sys.path.insert(0,str(ROOT/'motion_sign'));from corpus import load_scene,DEV,TEST,AM
from exit import *
def sh(b):return hashlib.sha256(b).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def wr(p,x):
 b=(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
 return sh(b)
def code():return {n:sh((P/n).read_bytes())for n in ('exit.py','study.py')}
def scene(i):
 x=load_scene(i);assert rd(Path(os.environ['MS_STORE'])/f'seal-{i:02}.json')['pins']==x.files;return x
def freeze():
 dev=[]
 for i in DEV:
    s=scene(i);v=s.x[::5,:s.moving_pool].reshape(-1,2);dev.append(v[np.isfinite(v).all(1)])
 v=np.concatenate(dev);lo=[float(np.quantile(v[:,j],a))for j,a in enumerate((.2,.15))];hi=[float(np.quantile(v[:,j],a)) for j,a in enumerate((.8,.85))];assert np.all(np.asarray(hi)>lo);files=[]
 for i in TEST:
    s=scene(i);x=(s.x-lo)/(np.asarray(hi)-lo)
    z={k:proposals(conditions(x,84000+i,k))for k in CONDITIONS};files.append(wr(ST/f'{i}.json',dict(z=z,code=code())));print('frozen test clip',len(files),flush=True)
 h=wr(ST/'seal.json',dict(code=code(),lo=lo,hi=hi,files=files));wr(OUT/'seal.json',dict(code=code(),seal=h,development=4,test=12,conditions=4))
def score():
 s=rd(ST/'seal.json');assert s['code']==code()and sh((ST/'seal.json').read_bytes())==rd(OUT/'seal.json')['seal'];out=[]
 for i,h in zip(TEST,s['files'],strict=True):
    f=ST/f'{i}.json';assert sh(f.read_bytes())==h;z=rd(f)['z'];scene0=scene(i);x=(scene0.x-s['lo'])/(np.asarray(s['hi'])-s['lo']);true=gold(x);ins=inside(x);t,j=np.where(ins[:-2]&~ins[1:-1]);direct={(int(a),int(b))for a,b in zip(t,j)if label(x,int(a),int(b))=='+'};assert true==direct;r={}
    for k,pp in z.items():
       tt={(a,b):label(x,a,b)for a,b,arms in pp};assert len(tt)==len(pp);r[k]={}
       for a in ARMS:
          ss={(t,j)for t,j,flags in pp if a in flags};tp=sum(tt[x]=='+'for x in ss);fp=sum(tt[x]=='-'for x in ss);un=sum(tt[x]=='?'for x in ss);assert tp==len(ss&true) and tp+fp+un==len(ss);r[k][a]=dict(tp=tp,fp=fp,unknown=un,gold=len(true))
    out.append(dict(period='AM'if i in AM else 'PM',conditions=r))
 d=dict(clips=out,code=code());q=calc(d);wr(OUT/'measurements.json',d);wr(OUT/'summary.json',q);print(q['criteria'],q['total']['both'],'base',q['total']['base']['G'])
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()

