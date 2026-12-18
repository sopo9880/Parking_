from pathlib import Path
import sys,os,json
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/midgap-route-bridge';S=Path(os.environ['LOCALAPPDATA'])/'ParkingMidgapRouteBridge01';sys.path.insert(0,str(R/'viewport_exit_evidence'))
from study import scene,DEV,TEST,AM,rd,wr,sh
from routebridge import *
def code():return {n:sh((P/n).read_bytes())for n in('run.py','routebridge.py')}
def freeze():
 obs=[];mid=[];clips=[]
 for i in DEV:
    s=scene(i)
    for t,j,b in cases(s.x,s.moving_pool):
       dest=s.x[t+10,j]
       # Train on main endpoint-moving windows only to avoid many stationary references.
       if np.linalg.norm(b[2]-b[1])>=4 and np.isfinite(dest).all():obs.append(b);mid.append(dest);clips.append(i)
 m=train(obs,mid,clips);files=[]
 for i in TEST:
    s=scene(i);r=[]
    for t,j,b in cases(s.x,s.moving_pool):
       pp,ok=bridge(m,b);r.append([t,j,float(np.linalg.norm(b[2]-b[1])),bool(ok['K']),{k:v.tolist()for k,v in pp.items()}])
    files.append(wr(S/f'{i}.json',r));print('predictions',len(files),flush=True)
 h=wr(S/'seal.json',dict(code=code(),files=files));wr(O/'seal.json',dict(code=code(),h=h,training=len(obs),development=4,evaluation=12))
def score():
 z=rd(S/'seal.json');assert z['code']==code()and sh((S/'seal.json').read_bytes())==rd(O/'seal.json')['h'];out=[]
 for i,h in zip(TEST,z['files'],strict=True):
    f=S/f'{i}.json';assert sh(f.read_bytes())==h;s=scene(i);bins={k:{}for k in ('all','near','moving','bent','K_supported')};miss=0
    for t,j,disp,ok,pp in rd(f):
       y=s.x[t+10,j]
       if not np.isfinite(y).all():miss+=1;continue
       tags=['all','moving'if disp>=4 else'near']
       if disp>=4 and ok:tags.append('K_supported')
       if disp>=4 and np.linalg.norm(np.array(pp['L'])-y)>=1:tags.append('bent')
       for key in tags:
          for a,x in pp.items():add(bins[key],a,np.asarray(x),y)
    out.append({**bins,'missing_midpoint':miss})
 # Only pooled integer-error histograms, never per-coordinate records.
 agg={}
 for k in ('all','near','moving','bent','K_supported'):
    agg[k]={}
    for a in ARMS:
       c=Counter()
       for r in out:c.update(r[k].get(a,{}))
       agg[k][a]=dict(c)
 d=dict(code=code(),aggregate=agg,missing_midpoint=sum(r['missing_midpoint']for r in out));q=summarize([agg]);assert q==summarize(out);wr(O/'measurements.json',d);wr(O/'summary.json',q);print(q['criteria'],q['slices']['moving'],flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()

