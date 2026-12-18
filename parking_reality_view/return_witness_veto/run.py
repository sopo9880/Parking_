from pathlib import Path
import os,sys,json,hashlib
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/return-witness-veto';V=R/'viewport_exit_evidence';sys.path.insert(0,str(V))
from study import scene,TEST,AM,BASE,sh,wr,rd
from exit import proposals,gold,label,inside
from veto import *
S=BASE/'ParkingReturnWitnessVeto01';VST=BASE/'ParkingViewportExitEvidence01'
def code():return {n:sh((P/n).read_bytes())for n in ('run.py','veto.py')}
def settings():
 b=rd(VST/'seal.json');assert sh((VST/'seal.json').read_bytes())==rd(R/'reports/viewport-exit-evidence/seal.json')['seal'];return b
def freeze():
 b=settings();files=[]
 for i in TEST:
    s=scene(i);x=(s.x-b['lo'])/(np.array(b['hi'])-b['lo']);z={}
    for k in MODES:
       obs=observed(x,84000+i,k);ret=[]
       for t,j,flags in proposals(obs):
          if 'G'not in flags:continue
          rr=witnesses(obs,t,j);ret.append([t,j,rr])
       z[k]=ret
       if k=='short':
          before=rd(VST/f'{i}.json')['z']['both'];assert [(t,j)for t,j,_ in ret]==[(t,j)for t,j,flags in before if 'G'in flags]
    files.append(wr(S/f'{i}.json',z));print('sealed clip',len(files),flush=True)
 h=wr(S/'seal.json',dict(code=code(),files=files));wr(O/'seal.json',dict(code=code(),seal=h,clips=12,conditions=3))
def score():
 b=settings();se=rd(S/'seal.json');assert se['code']==code()and sh((S/'seal.json').read_bytes())==rd(O/'seal.json')['seal'];out=[]
 for i,h in zip(TEST,se['files'],strict=True):
    path=S/f'{i}.json';assert sh(path.read_bytes())==h;z=rd(path);s=scene(i);x=(s.x-b['lo'])/(np.asarray(b['hi'])-b['lo']);truth=gold(x);m={}
    for k in MODES:
       m[k]={}
       for a in ARMS:
          c=dict(tp=0,fp=0,unknown=0,gold=len(truth),removed_self=0,removed_other=0,late=0)
          for t,j,rr in z[k]:
             # A record at the archive end stays live for every arm (never silently omitted).
             lab=label(x,t,j);assert (lab=='+')==((t,j)in truth)
             if rr is None:c['late']+=1
             if rr and a in rr:
                u,orig=rr[a];c['removed_self'if j==orig else 'removed_other']+=1
             else:c[{'+':'tp','-':'fp','?':'unknown'}[lab]]+=1
          m[k][a]=c
       assert all(sum(m[k][a][kk]for kk in ('tp','fp','unknown','removed_self','removed_other'))==len(z[k])for a in ARMS)
    out.append(dict(period='AM'if i in AM else 'PM',m=m))
 d=dict(code=code(),clips=out);q=totals(d);wr(O/'measurements.json',d);wr(O/'summary.json',q);print(q['criteria'],q['total'],flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()

