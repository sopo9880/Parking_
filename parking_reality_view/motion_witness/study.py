from pathlib import Path
import sys,os,hashlib,json
from collections import Counter
PTH=Path(__file__).resolve().parent;O=PTH.parent/'reports/motion-witness';sys.path.insert(0,str(PTH.parent/'dwell_bounds'))
from db_io import data,TEST,AM
from witness import *
from bm_stats import calc
KEYS='windows moving slow strong tp fp strong_hit'.split()
def empty():return {k:Counter({t:0 for t in KEYS}) for k in METHODS}
def add(tab,xx,yy,r):
 moving,strong=actual(xx);p,v=measure(yy,r);cases=0
 for j in range(0,len(xx),97):
    chk=independent(yy[j],r);assert all(chk[k]==p[k][j] for k in METHODS);cases+=1
 for k,h in p.items():
    z=tab[k];z['windows']+=len(xx);z['moving']+=int(moving.sum());z['slow']+=int((~moving).sum());z['strong']+=int(strong.sum());z['tp']+=int((h&moving).sum());z['fp']+=int((h&~moving).sum());z['strong_hit']+=int((h&strong).sum())
 return cases
def main():
 strata={a:{arm:empty() for arm in 'ZBX'} for a in ['am','pm']};checks=0;tracks=0
 for n in TEST:
    raw,_=data(n);ss=strata['am' if n in AM else 'pm'];tracks+=raw.shape[1]
    for c in range(raw.shape[1]):
        x=raw[:,c];ii=windows(x)
        if not len(ii):continue
        rng=np.random.default_rng(67107+317*n+c);noise=disk(len(x),rng);assert np.hypot(noise[:,0],noise[:,1]).max()<=.03+1e-12;y=x+noise;v=y.copy();v[np.arange(len(x))%127==0,0]+=.15;xx=x[ii]
        for arm,yy,r in [('Z',xx,0),('B',y[ii],.03),('X',v[ii],.03)]:checks+=add(ss[arm],xx,yy,r)
    print('processed',n,flush=True)
 real={a:{k:{t:strata['am'][a][k][t]+strata['pm'][a][k][t] for t in KEYS} for k in METHODS} for a in 'ZBX'};sy={}
 for tag,period in [('ten',10),('five',5)]:
    t=np.arange(501)%period;clean=np.c_[np.minimum(t,period-t)*.04,np.zeros(len(t))];ii=windows(clean);tab=empty()
    for i in range(64):noise=disk(len(clean),np.random.default_rng(8033+period*97+i));checks+=add(tab,clean[ii],(clean+noise)[ii],.03)
    sy[tag]=tab
 pub=dict(real=real,strata=strata,synthetic=sy,checks=checks,tracks=tracks,code={n:hashlib.sha256((PTH/n).read_bytes()).hexdigest() for n in ('PROTOCOL_ko.md','witness.py','study.py','bm_stats.py')});out=calc(pub)
 for n,z in [('measurements',pub),('summary',out)]:(O/(n+'.json')).write_text(json.dumps(z,indent=1)+'\n','utf8',newline='\n');
 print(out,real['B'],real['X']['P'],sy['five']['P'],checks)
if __name__=='__main__':main()

