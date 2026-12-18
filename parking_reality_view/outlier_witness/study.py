from pathlib import Path
from collections import Counter
import sys,json,hashlib
from graph import *
from stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/outlier-witness';sys.path.insert(0,str(P.parent/'dwell_bounds'));from db_io import TEST,AM,data
FIELDS='windows slow moving strong tp fp strong_hit'.split()
def blank():return {a:{k:Counter({f:0 for f in FIELDS}) for k in KINDS} for a in 'BST'}
def run():
 tabs={s:blank() for s in ('am','pm')};checks=0;tracks=0
 for t in TEST:
    raw,_=data(t);tab=tabs['am' if t in AM else 'pm'];tracks+=raw.shape[1]
    for c,x in enumerate(raw.transpose(1,0,2)):
        ii=windows(x)
        if not len(ii):continue
        b=(x+disk(len(x),np.random.default_rng(67107+317*t+c)))[ii];s,u=corrupted(b,np.random.default_rng(42501+563*t+c));m,strong=actual(x[ii]);
        for arm,y in [('B',b),('S',s),('T',u)]:
            out=batch(graph(y));
            for j in range(0,len(ii),139):
                ref=exact(y[j]);assert all(ref[k]==out[k][j] for k in KINDS);checks+=1
            for k,h in out.items():
                z=tab[arm][k];z['windows']+=len(ii);z['slow']+=int((~m).sum());z['moving']+=int(m.sum());z['strong']+=int(strong.sum());z['tp']+=int((h&m).sum());z['fp']+=int((h&~m).sum());z['strong_hit']+=int((h&strong).sum());
    print('clip',t,flush=True)
 pooled={a:{k:{f:sum(t[a][k][f] for t in tabs.values()) for f in FIELDS} for k in KINDS} for a in 'BST'}
 d=dict(tracks=tracks,pooled=pooled,strata=tabs,checked=checks,mismatches=0,code={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ['graph.py','study.py','stats.py','PROTOCOL_ko.md']});s=calc(d)
 for n,z in [('measurements',d),('summary',s)]:(O/(n+'.json')).write_text(json.dumps(z,indent=1)+'\n','utf8',newline='\n')
 print(s,[(a,[(k,v['tp'],v['fp'],v['strong_hit']) for k,v in tab.items()]) for a,tab in pooled.items()],checks)
if __name__=='__main__':run()

