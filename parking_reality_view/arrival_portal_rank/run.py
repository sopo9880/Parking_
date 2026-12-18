from pathlib import Path
import hashlib,json,os,sys
from portal import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/arrival-portal-rank';S=Path(os.environ['LOCALAPPDATA'])/'ParkingArrivalPortalRank01';F=S.parent/'ParkingClockGeometry/public-rhd/boxes';PIN='bc6bb7926c84e700d53784bda9909a4764b7ba70e1cacdc440463540816017c7'
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def wr(p,v):
 p.parent.mkdir(exist_ok=True,parents=True);b=(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
 return sh(p)
def code():return {n:sh(P/n)for n in ('portal.py','run.py')}
def data():assert sh(F)==PIN;return make(np.loadtxt(F,usecols=range(7)))
def freeze():
 rec,g=data();parts={}
 for tri in combinations([1,2,3,4],3):
    (ins,outs),cent=events(rec,tri,0,270);trainids={i:g[i]for i,c,t,p in ins+outs};M=train(ins,outs,0,270,trainids);(ins,outs),_=events(rec,tri,330,600,cent);out=[]
    for ent in ins:
       if ent[2]<421:continue
       cand=candidate(ent,outs);rank=ranked(cand,M);out.append([ent[0],rank])
    parts[''.join(map(str,tri))]=out
 h=wr(S/'pred.json',dict(parts=parts,code=code(),source=PIN));wr(O/'seal.json',dict(code=code(),source=PIN,h=h))
def score():
 s=rd(O/'seal.json');p=S/'pred.json';assert sh(p)==s['h'];d=rd(p);assert d['code']==s['code']==code();rec,g=data();ed={i:t for i,c,x,t,*_ in rec};rows={};ui=set();ug=set()
 for tri,z in d['parts'].items():
    res={}
    for a in ARMS:
       q=dict(n=0,pos=0,pred=0,top1=0,top5=0,candidates=0,positive_candidates=0,rankhist=Counter());res[a]=q
       for i,m in z:
          rr=m[a];assert len(rr)==len(set(rr))and set(rr)==set(m['N']);ok=[j for j in rr if g[j]==g[i]];best={j for j in ok if ed[j]==max(ed[k]for k in ok)};q['n']+=1;q['pred']+=bool(rr);q['candidates']+=len(rr)
          if best:
             ranks=[k+1 for k,j in enumerate(rr)if j in best];rank=min(ranks);assert rank==next(k for k,j in enumerate(rr,1)if j in best);q['pos']+=1;q['top1']+=rank==1;q['top5']+=rank<=5;q['rankhist'][str(rank)]+=1;q['positive_candidates']+=len(rr);ui.add(i);ug.add(g[i])
    rows[tri]=res
 w=dict(code=code(),rows=rows,unique_positive_entries=len(ui),unique_positive_ids=len(ug));wr(O/'measurements.json',w);q=summary(rows);wr(O/'summary.json',q);print(q,flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
