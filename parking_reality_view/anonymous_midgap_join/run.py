import os,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/anonymous-midgap-join';S=Path(os.environ['LOCALAPPDATA'])/'ParkingAnonymousMidgapJoin01';sys.path.insert(0,str(R/'viewport_exit_evidence'))
from study import scene,TEST,AM,sh,rd,wr
from join import *
def code():return {n:sh((P/n).read_bytes())for n in ('join.py','run.py')}
def freeze():
 hashes=[]
 for i in TEST:
    s=scene(i);x=s.x;out={c:[]for c in 'CS'}
    for t in range(5,len(x)-25,30):
       for c in 'CS':
          a,aa,b,bb=observed(x,t,c,np.random.default_rng(120000+i*100000+t*2+(c=='S')));zs=pairing(aa,bb)
          pos={int(j):k for k,j in enumerate(b)}
          for m,j in enumerate(a):
             if j>=s.moving_pool or np.linalg.norm(x[t,j]-x[t-5,j])<1:continue
             zz={};truth=pos.get(int(j),-1)
             for arm,k in [(arm,v[m])for arm,v in zs.items()]+[('O',truth)]:
                zz[arm]=None if k<0 else [int(b[k]),middle(aa[m],bb[k]).tolist()]
             out[c].append([t,int(j),zz])
    hashes.append(wr(S/f'{i}.json',out));print('sealed',len(hashes),flush=True)
 h=wr(S/'seal.json',dict(code=code(),hashes=hashes));wr(O/'seal.json',dict(code=code(),seal=h,evaluation=12,conditions=2))
def score():
 seal=rd(S/'seal.json');assert rd(O/'seal.json')['seal']==sh((S/'seal.json').read_bytes())and seal['code']==code();rows=[]
 for i,h in zip(TEST,seal['hashes'],strict=True):
    f=S/f'{i}.json';assert sh(f.read_bytes())==h;d=rd(f);x=scene(i).x;r={'period':'AM'if i in AM else 'PM'}
    for c in 'CS':
       r[c]={a:dict(n=0,missing=0,joint=0,right_far=0,wrong=0,wrong_near=0,hold=0)for a in ARMS};assert len({(t,j)for t,j,zz in d[c]})==len(d[c])
       for t,j,zz in d[c]:
          y=x[t+10,j]
          for a,hyp in zz.items():
             q=r[c][a]
             if not np.isfinite(y).all():q['missing']+=1;continue
             q['n']+=1
             if hyp is None:q['hold']+=1;continue
             k,v=hyp;v=np.array(v)-y;ok=bool(np.dot(v,v)<=.25);assert ok==(np.hypot(*v)<=.5)
             if k!=j:q['wrong']+=1;q['wrong_near']+=int(ok)
             else:q['joint'if ok else'right_far']+=1
       assert r[c]['O']['wrong']==0 and r[c]['U']['joint']<=r[c]['V']['joint']
    rows.append(r)
 d=dict(code=code(),rows=rows);q=summ(rows);wr(O/'measurements.json',d);wr(O/'summary.json',q);print(q,flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()
