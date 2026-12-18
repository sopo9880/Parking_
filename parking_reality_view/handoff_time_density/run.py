from pathlib import Path
import os,sys,json,hashlib
from timing import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/handoff-time-density';S=Path(os.environ['LOCALAPPDATA'])/'ParkingHandoffTimeDensity01';F=S.parent/'ParkingClockGeometry/public-rhd/boxes';PIN='bc6bb7926c84e700d53784bda9909a4764b7ba70e1cacdc440463540816017c7'
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def wr(p,d):
 p.parent.mkdir(exist_ok=True,parents=True);b=(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
 return sh(p)
def code():return {n:sh(P/n)for n in ('run.py','timing.py')}
def data():
 assert sh(F)==PIN;return fragments(np.loadtxt(F,usecols=range(7),ndmin=2))
def freeze():
 rec,_=data();cases={}
 for tri in combinations(CAMS,3):
    a,b=events(rec,tri,0,270);m=fit(a,b,0,270);i,o=events(rec,tri,330,600);q=infer(i,o,m,330);cases[''.join(map(str,tri))]=q
 h=wr(S/'pred.json',dict(code=code(),source=PIN,cases=cases));wr(O/'seal.json',dict(code=code(),source=PIN,h=h,triads=4))
def score():
 s=rd(O/'seal.json');f=S/'pred.json';assert sh(f)==s['h'];d=rd(f);assert d['code']==code() and d['source']==PIN;rec,gold=data();end={j:t for j,c,x,t in rec};rows={}
 for tri,ins in d['cases'].items():
    dupgold=set();q={a:Counter(n=0,pos=0,tp=0,pred=0,wrong=0,miss=0,absent_fp=0)for a in ARMS}
    for i,cands,ans in ins:
       pos=[j for j in cands if gold[j]==gold[i]];best={j for j in pos if end[j]==max(end[k]for k in pos)}
       for a,j in ans.items():
          r=q[a];r['n']+=1;r['pos']+=bool(best);r['tp']+=int(j in best);r['pred']+=int(j is not None);r['wrong']+=int(j is not None and j not in best);r['absent_fp']+=int(j is not None and not best);r['miss']+=int(bool(best)and j not in best)
    rows[tri]=q
 v=dict(code=code(),rows=rows);q=sumup(rows);wr(O/'measurements.json',v);wr(O/'summary.json',q);print(q['criteria'],q['total'],flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
