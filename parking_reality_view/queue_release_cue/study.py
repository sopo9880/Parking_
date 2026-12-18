from pathlib import Path
import sys,os,json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent;OUT=ROOT/'reports'/'queue-release-cue';ST=Path(os.environ.get('QLE01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingQueueRelease01'))
sys.path.insert(0,str(ROOT/'motion_sign'));os.environ.setdefault('MS_STORE',str(Path(os.environ['LOCALAPPDATA'])/'ParkingMotionSign20261217'))
from corpus import load_scene,DEV,TEST
from cue import *
from qle_stats import calc
def sh(b):return hashlib.sha256(b).hexdigest()
def wr(p,x):
 b=(json.dumps(x,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode();p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
 return sh(b)
def read(p):return json.loads(p.read_bytes())
def scene(i):
 x=load_scene(i);assert read(Path(os.environ['MS_STORE'])/f'seal-{i:02}.json')['pins']==x.files;return x
def code():return {k:sh((P/k).read_bytes())for k in ('study.py','cue.py','qle_stats.py')}
def freeze():
 dev=[];dev_n=0
 for i in DEV:
    x=scene(i)
    for c in cases(x.x,x.moving_pool):
       dev_n+=1;y=truth(x.x,c)
       if y is not None:dev.append((c,y))
 assert len(dev)>0;counts,p=train(dev);s0=dict(n=len(dev),dropped=dev_n-len(dev),counts=counts,p=p,code=code());wr(OUT/'development.json',s0);h={}
 for i in TEST:
    x=scene(i);cc=cases(x.x,x.moving_pool);z=[dict(c=c,scores=predict(c,p)) for c in cc];h[str(i)]=wr(ST/f'{i}.json',z)
 seal=dict(dev=sh((OUT/'development.json').read_bytes()),files=h,code=code());wr(ST/'seal.json',seal);wr(OUT/'seal.json',dict(code=code(),dev=seal['dev'],sha=sh((ST/'seal.json').read_bytes()),clips=len(h)));print('sealed',len(dev),'development cases; 12 unseen clips',flush=True)
def score():
 s=read(ST/'seal.json');assert s['code']==code() and sh((ST/'seal.json').read_bytes())==read(OUT/'seal.json')['sha'];dev=read(OUT/'development.json');p=dev['p'];d={};ys=[];ss={a:[] for a in ARMS}
 for num,i in enumerate(TEST):
    z=ST/f'{i}.json';assert sh(z.read_bytes())==s['files'][str(i)];rows=read(z);x=scene(i);t=dict(cases=len(rows),missing=0,front=0,rear=0,cells={})
    for v in rows:
       c=v['c'];y=truth(x.x,c);assert v['scores']==predict(c,p)
       if y is None:t['missing']+=1;continue
       cell=''.join(str(c[k]) for k in ['s','l','r']);tab=t['cells'].setdefault(cell,[0,0]);tab[0]+=1;tab[1]+=y;t['front']+=c['front'];t['rear']+=c['rear'];ys.append(y)
       for a in ARMS:ss[a].append(v['scores'][a])
    d[str(num+1)]=t
 data=dict(clips=d,p=p,code=code());q=calc(data)
 for a in ARMS:
    sse=sum((v-y)**2 for v,y in zip(ss[a],ys,strict=True));assert abs(sse-q['methods'][a]['sse'])<1e-8
    direct=sum(sum(w for w,z in zip(ys,ss[a]) if z>=u)/sum(z>=u for z in ss[a]) for y,u in zip(ys,ss[a]) if y)/sum(ys);assert abs(direct-q['methods'][a]['ap'])<1e-10
 wr(OUT/'measurements.json',data);wr(OUT/'summary.json',q);print({k:v for k,v in q.items()if k!='by'},'counts',sum(v['cases'] for v in d.values()),sum(v['missing']for v in d.values()),sum(v['front']for v in d.values()),sum(v['rear']for v in d.values()),flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
