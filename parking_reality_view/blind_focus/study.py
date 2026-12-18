from pathlib import Path
import sys,json,hashlib
from collections import Counter
from blind import *
from stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/blind-focus';sys.path.insert(0,str(P.parent/'view_change'));from bench import inventory,SRC,RAW,image,canonical,put
from data import fixed
def run():
 rows=inventory();cv2.setNumThreads(1);groups={};checks=0
 with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
    for split in ('train','validation'):
        rs=sorted((r for r in rows if r['source']=='ndis' and r['key'].split('/')[0]==split),key=lambda r:r['pixel']);assert len(rs)==(112 if split=='train' else 30);tab={a:{k:Counter(tp=0,fp=0,tn=0,fn=0) for k in METHODS} for a in ARMS};all_right={a:Counter({k:0 for k in METHODS}) for a in ARMS}
        for i,r in enumerate(rs):
            x=image(f,r);side=i%2;xx=degrade(x,side,37601+i+(0 if split=='train' else 200));assert np.array_equal(x[:,slice(x.shape[1]//2,None) if side==0 else slice(None,x.shape[1]//2)],xx['B'][:,slice(x.shape[1]//2,None) if side==0 else slice(None,x.shape[1]//2)])
            for a,y in xx.items():
                audit=i%7==0;pr=rules(y,audit);checks+=8*int(audit);truth=np.array([a=='F' or (a in 'BX' and j%2==side) for j in range(4)]);
                for k,v in pr.items():
                    tab[a][k].update(tp=int(np.sum(v&truth)),fp=int(np.sum(v&~truth)),tn=int(np.sum(~v&~truth)),fn=int(np.sum(~v&truth)));all_right[a][k]+=int(np.array_equal(v,truth))
        groups[split]=dict(n=len(rs),t=tab,whole_right=all_right);print('done',split,len(rs),flush=True)
 d=dict(groups=groups,checked=checks,code={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('blind.py','stats.py','study.py','PROTOCOL_ko.md')});out=calc(d);put(O/'measurements.json',canonical(d));put(O/'summary.json',canonical(out));print(out['criteria']);print({g:{a:[(k,z['tp'],z['fp']) for k,z in ms.items()] for a,ms in s['t'].items()} for g,s in groups.items()},checks)
if __name__=='__main__':run()

