from pathlib import Path
import sys,hashlib,json
from collections import Counter
from burst import *
from stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/burst-focus';sys.path.insert(0,str(P.parent/'view_change'));from bench import inventory,SRC,RAW,image,canonical,put
from data import fixed
def run():
 rows=inventory();cv2.setNumThreads(1);groups={};chk=0
 with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
    for g in ('train','validation'):
        rs=sorted((r for r in rows if r['source']=='ndis' and r['key'].split('/')[0]==g),key=lambda r:r['pixel']);tab={a:{k:Counter(tp=0,fp=0,tn=0,fn=0) for k in 'SAC'} for a in 'NIFJO'};neg=Counter();mm=0
        for i,r in enumerate(rs):
            pic=image(f,r);ss=i%2;ps=pairs(pic,ss,53401+i+(0 if g=='train' else 300));
            for a,(x,y) in ps.items():
                audit=i%9==0;pr,no=predict(x,y,audit);neg[a]+=sum(no);chk+=4*int(audit);truth=np.array([a!='N' and j%2==ss for j in range(4)])
                if a=='O':mm+=int(not np.array_equal(pr['S'],pr['A']) or not np.array_equal(pr['A'],pr['C']))
                if a=='F':mm+=int(not np.array_equal(pr['C'],pr['S']))
                for k,v in pr.items():tab[a][k].update(tp=int((v&truth).sum()),fp=int((v&~truth).sum()),tn=int((~v&~truth).sum()),fn=int((~v&truth).sum()))
        groups[g]=dict(n=len(rs),tab=tab,nonpositive=neg,control_mismatch=mm);print('done',g,len(rs),flush=True)
 d=dict(groups=groups,checked=chk,code={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('burst.py','stats.py','study.py','PROTOCOL_ko.md','inspect_pair.py')});res=calc(d);put(O/'measurements.json',canonical(d));put(O/'summary.json',canonical(res));print(res['criteria'],chk);print({g:{a:[(k,q['tp'],q['fp']) for k,q in m.items()] for a,m in z['tab'].items()} for g,z in groups.items()},flush=True)
if __name__=='__main__':run()

