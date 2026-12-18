from pathlib import Path
import sys,json
from fetch import digest,S
from fit import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/fragment-velocity-fit'
def rd(f):return json.loads(f.read_bytes())
def wr(f,d):
 b=(json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
 if f.exists():assert f.read_bytes()==b
 else:f.write_bytes(b)
 return digest(b)
def code():return {n:digest((P/n).read_bytes())for n in ('run.py','fit.py','fetch.py')}
def src(r):
 b=(S/(r['site']+'_'+str(r['window'])+'.csv')).read_bytes();assert digest(b)==r['sha256'];x,inf=timeline(b,r['start_ms']);assert inf['rows']==r['rows'];return x,inf
def freeze():
 reg=rd(S/'sources.json');wr(O/'sources.json',reg);ff=[]
 for ix,r in enumerate(reg['windows']):
    x,ss=src(r);out={c:[]for c in 'CWD'}
    for t in range(5,275,30):
       for c in 'CWD':
          a,aa,b,bb=fragments(x,t,c,491000+ix*1000+t);A=approx(aa,True);B=approx(bb,False);tabs={arm:link(A[arm],B[arm])for arm in 'BRF'};dest={int(j):k for k,j in enumerate(b)}
          for i,j in enumerate(a):
             if np.linalg.norm(x[t,j]-x[t-5,j])<1:continue
             preds={}
             for arm in ARM:
                oracle=arm.startswith('O');f=arm[-1];k=dest.get(int(j),-1)if oracle else tabs[f][i];preds[arm]=None if k<0 else [int(b[k]),midpoint(A[f],B[f],i,k).tolist()]
             out[c].append([t,int(j),preds])
    ff.append(wr(S/f'pred{ix}.json',out));print('precommitted',ix+1,flush=True)
 h=wr(S/'pred_seal.json',dict(code=code(),src=digest((S/'sources.json').read_bytes()),files=ff));wr(O/'seal.json',dict(code=code(),h=h,source=digest((S/'sources.json').read_bytes())))
def score():
 seal=rd(S/'pred_seal.json');assert seal['code']==code()and digest((S/'pred_seal.json').read_bytes())==rd(O/'seal.json')['h'];rows=[]
 for ix,(r,h)in enumerate(zip(rd(O/'sources.json')['windows'],seal['files'],strict=True)):
    f=S/f'pred{ix}.json';assert digest(f.read_bytes())==h;x,ss=src(r);out={'site':r['site'],'window':r['window'],'inputs':ss}
    for c,kk in rd(f).items():
       aa={a:dict(n=0,joint=0,right_far=0,wrong=0,hold=0,missing=0,error_mm_correct=0)for a in ARM}
       for t,j,preds in kk:
          y=x[t+10,j]
          for arm,hyp in preds.items():
             q=aa[arm]
             if not np.isfinite(y).all():q['missing']+=1;continue
             q['n']+=1
             if hyp is None:q['hold']+=1;continue
             k,v=hyp
             if k!=j:q['wrong']+=1;continue
             vec=np.array(v)-y;e=np.linalg.norm(vec);assert np.isclose(e,np.hypot(*vec));q['joint'if e<=.5 else'right_far']+=1;q['error_mm_correct']+=int(np.rint(e*1000))
       out[c]=aa
    rows.append(out)
 d=dict(code=code(),rows=rows);wr(O/'measurements.json',d);q=summary(rows);wr(O/'summary.json',q);print(q['criteria'],flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
