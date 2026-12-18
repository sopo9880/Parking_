from pathlib import Path
import os,sys,json,hashlib
from size import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/handoff-relative-size';S=Path(os.environ['LOCALAPPDATA'])/'ParkingHandoffRelativeSize01';F=S.parent/'ParkingClockGeometry/public-rhd/boxes';PIN='bc6bb7926c84e700d53784bda9909a4764b7ba70e1cacdc440463540816017c7'
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def wr(p,x):p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((json.dumps(x,sort_keys=True,indent=1)+'\n').encode())
def source():assert sh(F)==PIN;return fragments(np.loadtxt(F,usecols=range(7)))
def code():return {n:sh(P/n)for n in ('size.py','run.py','protocol.md')}
def freeze():
 rows,_,bad=source();sets0,sizes=sets(rows);wr(S/'ranks.json',sets0);wr(O/'seal.json',dict(source=PIN,code=code(),h=sh(S/'ranks.json'),fit_n=sizes,bad_fragments=bad))
def score():
 s=rd(O/'seal.json');assert s['h']==sh(S/'ranks.json')and s['code']==code();rows,g,bad=source();assert s['bad_fragments']==bad;q=rd(S/'ranks.json');rec={v[0]:v for v in rows};tots={};uid=set();ug=set()
 for tri,cases in q.items():
  z={a:dict(n=0,answers=0,positive=0,top1=0,top5=0,top10=0,pairs=0,hist=Counter())for a in ARMS}
  cams=set(map(int,tri))
  for i,arms in cases:
   _,c,t,_,_,_=rec[i];pool={j for j,b,_,e,_,_ in rows if b in cams and b!=c and 210<=e and 0<t-e<=90};assert all(set(v)==pool and len(v)==len(pool)for v in arms.values());pos=[j for j in pool if g[j]==g[i]]
   if pos:
    last=max(rec[j][3]for j in pos);pos={j for j in pos if rec[j][3]==last};uid.add(i);ug.add(g[i])
   for a,v in arms.items():
    d=z[a];d['n']+=1;d['answers']+=int(bool(v));d['pairs']+=len(v)
    if pos:
     rank=min(v.index(j)+1 for j in pos);assert rank==next(k for k,j in enumerate(v,1)if j in pos);d['positive']+=1;d['top1']+=int(rank==1);d['top5']+=int(rank<=5);d['top10']+=int(rank<=10);d['hist'][str(rank)]+=1
  tots[tri]=z
 d=dict(rows=tots,unique_positive_arrivals=len(uid),unique_positive_ids=len(ug));wr(O/'measurements.json',d);su=summarize(tots);wr(O/'summary.json',su);print(su,flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
