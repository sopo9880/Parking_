import os,sys,json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;ROOT=P.parent;OUT=ROOT/'reports/motion-onset-budget';BASE=Path(os.environ['LOCALAPPDATA']);ST=BASE/'ParkingMotionOnsetBudget01';os.environ.setdefault('MS_STORE',str(BASE/'ParkingMotionSign20261217'))
sys.path.insert(0,str(ROOT/'motion_sign'));from corpus import load_scene,AM,PM
from mob import *
from mob_stats import calc
GROUPS=[[1,2,10],[12,22,13],[23,14,26],[16,27,18],[29,20,30]]
def rd(p):return json.loads(p.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
def wr(p,z):
 b=(json.dumps(z,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
 return sha(b)
def code():return {n:sha((P/n).read_bytes())for n in ('study.py','mob.py','mob_stats.py')}
def scene(i):
 x=load_scene(i);assert rd(Path(os.environ['MS_STORE'])/f'seal-{i:02}.json')['pins']==x.files;return x
def freeze():
 seals=[]
 for g,ids in enumerate(GROUPS):
    xx=[scene(i)for i in ids];L=min(len(v.x)for v in xx);raw=np.stack([cue(v.x[:L])for v in xx],1);arms={}
    for s in (2,4):
       for ph in range(s):
          for off in range(3):
             u={a:schedule(raw,s,ph,off,a)for a in ARMS};assert all(len(z)==len(range(ph,L,s))for z in u.values());arms[f'{s}/{ph}/{off}']=u
    seals.append(wr(ST/f'{g}.json',dict(code=code(),L=L,discard=sum(len(v.x)-L for v in xx),arms=arms)));print('sealed schedule for group',g,flush=True)
 wr(ST/'seal.json',dict(code=code(),groups=seals));wr(OUT/'seal.json',dict(code=code(),hash=sha((ST/'seal.json').read_bytes()),groups=len(GROUPS)))
def score():
 seals=rd(ST/'seal.json');assert rd(OUT/'seal.json')['hash']==sha((ST/'seal.json').read_bytes()) and seals['code']==code();result=[]
 for g,ids in enumerate(GROUPS):
    f=ST/f'{g}.json';assert sha(f.read_bytes())==seals['groups'][g];v=rd(f);L=v['L'];xx=[scene(i)for i in ids];ee=[]
    for x in xx:
       p=x.x[:L,:x.moving_pool];q=events(p);assert q==independent_events(p);ee.append(q)
    r=dict(events=[len(x)for x in ee],L=L,discard=v['discard'],period=['AM' if i in AM else 'PM' if i in PM else 'DEV'for i in ids],arms={})
    for k,arms in v['arms'].items():
       step,ph,off=map(int,k.split('/'));r['arms'][k]={a:summarize(z,ee,L,step,ph)for a,z in arms.items()}
    result.append(r)
 d=dict(groups=result,code=code());wr(OUT/'measurements.json',d);q=calc(d);wr(OUT/'summary.json',q);print('gates',q['criteria'],'events',q['events'],'2-step',q['rates']['2'],'4-step',q['rates']['4'],flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()

