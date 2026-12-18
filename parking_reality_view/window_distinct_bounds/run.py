import sys,os,json,hashlib
from pathlib import Path
from bounds import *
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/window-distinct-bounds';S=Path(os.environ['LOCALAPPDATA'])/'ParkingWindowDistinctBounds01';sys.path.insert(0,str(R/'arrival_portal_rank'));from portal import make,train,events,candidate,ranked,combinations
F=S.parent/'ParkingClockGeometry/public-rhd/boxes';PIN='bc6bb7926c84e700d53784bda9909a4764b7ba70e1cacdc440463540816017c7'
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def wr(p,x):
 p.parent.mkdir(exist_ok=True,parents=True);b=(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
 return sh(p)
def code():return {n:sh(P/n)for n in ('run.py','bounds.py')}
def source():assert sh(F)==PIN;return np.loadtxt(F,usecols=range(7))
def freeze():
 raw=source();rec,_=make(raw);out=[];aux=sh(R/'arrival_portal_rank/portal.py')
 for tri in combinations([1,2,3,4],3):
    (aa,bb),cent=events(rec,tri,0,270)
    # Dummy labels are distinct per role; neither learned T nor P uses labels.
    dummy={i:i for i,c,t,u in aa+bb};M=train(aa,bb,0,270,dummy)
    (allin,allout),_=events(rec,tri,-100,1000,cent);ec={i:e for e in allin for i in [e[0]]};oc={i:e for e in allout for i in [e[0]]}
    for sec in (30,60):
       for off in range(330,601-sec,sec):
          lo=off*15;hi=(off+sec)*15-1;rows=[(i,c,max(lo,round(s*15)),min(hi,round(e*15)))for i,c,s,e,x,y in rec if c in tri and round(e*15)>=lo and round(s*15)<=hi];top={}
          outs=[(i,c,e/15,oc[i][3])for i,c,s,e in rows]
          for i,c,s,e in rows:
             can=candidate((i,c,s/15,ec[i][3]),outs);top[i]=ranked(can,M)['P'][:5]
          lower,graph=narrow(rows,top);assert all(lower[k]==len(rows)-altmatching(len(rows),v)for k,v in graph.items());out.append(dict(seconds=sec,start=off,tri=''.join(map(str,tri)),rows=rows,lower=lower,top=top))
 h=wr(S/'pred.json',dict(code=code(),feature=aux,source=PIN,parts=out));wr(O/'seal.json',dict(code=code(),feature=aux,source=PIN,h=h,windows=len(out)))
def score():
 s=rd(O/'seal.json');f=S/'pred.json';assert sh(f)==s['h'];d=rd(f);assert code()==d['code']==s['code'];raw=source();rec,ids=make(raw);res=[]
 for z in d['parts']:
    rr=z['rows'];n=len(rr);top={int(k):v for k,v in z['top'].items()};low,graph=narrow(rr,top);assert low==z['lower'];edges=true_edges(rr,ids);uniq=len({ids[i]for i,c,s,e in rr});assert n-len(edges)==uniq
    tt=z['start'];en=tt+z['seconds'];sel=np.isin(raw[:,0],list(map(int,z['tri'])))&(raw[:,2]>=tt*15+1)&(raw[:,2]<=en*15)&(raw[:,5]>0)&(raw[:,6]>0);alln=len(set(raw[sel,1].astype(int)));assert alln>=uniq
    res.append(dict(seconds=z['seconds'],start_sec=tt,tri=z['tri'],n=n,unique=uniq,all_raw_unique=alln,lower=low,excluded={k:len(edges-v)for k,v in graph.items()},true_links=len(edges)))
 m=dict(code=code(),rows=res);wr(O/'measurements.json',m);q=summarize(res);wr(O/'summary.json',q);print(q,flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
