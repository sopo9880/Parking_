from pathlib import Path
import sys,os,json,hashlib
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/turn-transition-memory';ST=Path(os.environ['LOCALAPPDATA'])/'ParkingTurnTransitionMemory01';sys.path.insert(0,str(R/'viewport_exit_evidence'))
from study import scene,DEV,TEST,AM,rd,wr,sh
from transition import *
def code():return {n:sh((P/n).read_bytes())for n in('run.py','transition.py')}
def collect(s,phase):
 e=[];unfinished=0
 for j in range(s.moving_pool):
    v,c=events(s.x[:,j],phase);e.extend(v);unfinished+=c
 return e,unfinished
def train():
 ss=[scene(i)for i in DEV];fs={};counts={}
 for ph in (0,3):
    tr=[(list(cell),i,j) for s in ss for cell,i,j in collect(s,ph)[0]];fs[str(ph)]=tr;counts[str(ph)]=len(tr)
 h=wr(ST/'train.json',dict(code=code(),data=fs));wr(O/'seal.json',dict(code=code(),h=h,windows=counts,development=4))
def score():
 p=ST/'train.json';s=rd(O/'seal.json');assert sh(p.read_bytes())==s['h']and s['code']==code();ff={};rows=[]
 for ph in (0,3):
    tr=[(tuple(c),i,j)for c,i,j in rd(p)['data'][str(ph)]];f=fitted(tr);fs=fitted(tr,True);assert all(np.array_equal(v,fs[1][k])for k,v in f[1].items());ff[ph]=f,fs
 for i in TEST:
    s=scene(i);z=dict(period='AM'if i in AM else'PM')
    for ph in (0,3):
       e,c=collect(s,ph);v=metrics(e,*ff[ph]);v['terminal_or_gap']=c;z[str(ph)]=v
    rows.append(z);print('scored',len(rows),flush=True)
 d=dict(code=code(),rows=rows);q=summarize(rows);wr(O/'measurements.json',d);wr(O/'summary.json',q);print(q['criteria'],q['totals']['0']['all'],flush=True)
if __name__=='__main__':{'train':train,'score':score}[sys.argv[1]]()

