import json,sys
from fetch import S,digest,windows
from transfer import *
from pathlib import Path
P=Path(__file__).resolve().parent;O=P.parent/'reports/arterial-midgap-transfer'
from frozen_join import pairing,middle
def rd(f):return json.loads(f.read_bytes())
def wr(f,x):
 b=(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
 if f.exists():assert f.read_bytes()==b
 else:f.write_bytes(b)
 return digest(b)
def code():return {n:digest((P/n).read_bytes())for n in ('run.py','transfer.py','frozen_join.py','fetch.py')}
def getx(r):
 f=S/(r['site']+'_'+str(r['window'])+'.csv');b=f.read_bytes();assert digest(b)==r['sha256'];x,src=timeline(b,r['start_ms']);assert src['source_rows']==r['rows'];return x,src
def freeze():
 src=rd(S/'sources.json');wr(O/'sources.json',src);fs=[]
 for ix,row in enumerate(src['windows']):
    x,info=getx(row);out={c:[]for c in 'CS'}
    for t in range(1,55,6):
       for c in 'CS':
          a,aa,b,bb=extract(x,t,c,np.random.default_rng(160000+ix*100+t+(c=='S')*10000));mat=pairing(aa,bb);pos={int(j):k for k,j in enumerate(b)}
          for m,j in enumerate(a):
             if np.linalg.norm(x[t,j]-x[t-1,j])<1:continue
             z={arm:(None if k<0 else [int(b[k]),middle(aa[m],bb[k]).tolist()])for arm,k in [(a,v[m])for a,v in mat.items()]+[('O',pos.get(int(j),-1))]};out[c].append([t,int(j),z])
    fs.append(wr(S/f'pred{ix}.json',out))
 h=wr(S/'pred_seal.json',dict(code=code(),src=digest((S/'sources.json').read_bytes()),files=fs));wr(O/'seal.json',dict(code=code(),seal=h,source=digest((S/'sources.json').read_bytes()),windows=len(fs)))
def score():
 z=rd(S/'pred_seal.json');assert z['code']==code()and digest((S/'pred_seal.json').read_bytes())==rd(O/'seal.json')['seal'];rows=[]
 for ix,(src,h) in enumerate(zip(rd(O/'sources.json')['windows'],z['files'],strict=True)):
    x,info=getx(src);p=S/f'pred{ix}.json';assert digest(p.read_bytes())==h;rec=rd(p);r=dict(site=src['site'],window=src['window'],inputs=info)
    for c in 'CS':
       zz={a:dict(n=0,joint=0,right_far=0,wrong=0,hold=0,missing=0,wrong_near=0)for a in 'NVUO'}
       for t,j,d in rec[c]:
          y=x[t+2,j]
          for a,hyp in d.items():
             q=zz[a]
             if not np.isfinite(y).all():q['missing']+=1;continue
             q['n']+=1
             if hyp is None:q['hold']+=1;continue
             k,v=hyp;v=np.array(v)-y;near=np.dot(v,v)<=.25;assert near==(np.hypot(*v)<=.5)
             if k!=j:q['wrong']+=1;q['wrong_near']+=int(near)
             else:q['joint'if near else'right_far']+=1
       r[c]=zz
    rows.append(r)
 d=dict(code=code(),rows=rows);wr(O/'measurements.json',d);q=summarize(rows);wr(O/'summary.json',q);print('RESULT',q['criteria'],q['groups']['ALL'],flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
