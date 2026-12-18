from pathlib import Path
import sys,json,hashlib,zipfile
from collections import Counter
from align import *
from burst_base import prep
from stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/micro-alignment';sys.path.insert(0,str(P.parent/'view_change'));from bench import inventory,SRC,RAW,image,canonical,put
from data import fixed
sys.path.insert(0,str(P.parent/'frame_freshness'));from records import ARCHIVE,source_digest

def run():
 cv2.setNumThreads(1);rows=inventory();sim={};checked=0
 with fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb') as f:
    for g in ('train','validation'):
        rs=sorted((r for r in rows if r['source']=='ndis' and r['key'].split('/')[0]==g),key=lambda r:r['pixel']);t={a:{k:Counter(yes=0,shift_hit=0,correct_tiles=0,tp=0,tn=0) for k in 'ZPV'} for a in 'IGL'}
        for i,r in enumerate(rs):
            x=image(f,r);side=i%2;d=((1,0),(-1,0),(0,1),(0,-1))[i%4];ps=inputs(x,side,d,53401+i+(0 if g=='train' else 300));truth=np.array([j%2==side for j in range(4)]);
            for a,(u,v) in ps.items():
                audit=i%31==0;est=decide(objective(u,v,audit));checked+=100*int(audit);memo={};
                for k,e in est.items():
                    if e is None:continue
                    q=t[a][k];q['yes']+=1;q['shift_hit']+=int((a=='I' and e==(0,0)) or (a=='G' and e==d));
                    if a=='L':continue
                    if e not in memo:memo[e]=predict(u,shift(v,-e[0],-e[1]))[0]['C']
                    h=memo[e];tp=int((h&truth).sum());tn=int((~h&~truth).sum());q.update(correct_tiles=tp+tn,tp=tp,tn=tn)
        sim[g]=dict(n=len(rs),tab=t);print('synthetic',g,len(rs),flush=True)
 source_digest();nat={}
 with zipfile.ZipFile(ARCHIVE) as z:
    for c in range(1,6):
        tr=Counter(n=0,V_both=0,P_both=0,V_delta=0,P_delta=0,identical=0)
        for j in range(63,243,6):
            a,b=[prep(cv2.imdecode(np.frombuffer(z.read(f'c{c}/{i:08}.jpg'),np.uint8),cv2.IMREAD_GRAYSCALE)) for i in (j,j+1)];tr['n']+=1;tr['identical']+=int(np.array_equal(a,b));m=decide(objective(a,b));r=decide(objective(a,shift(b,1,0))); 
            for k in 'PV':
                x,y=m[k],r[k]
                if x is None or y is None:continue
                tr[k+'_both']+=1;tr[k+'_delta']+=int(y==(x[0]+1,x[1]))
        nat[str(c)]=tr
 q=dict(sim=sim,natural=nat,checked=checked,code={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('PROTOCOL_ko.md','align.py','burst_base.py','study.py','stats.py','inspect_pair.py')});out=calc(q);put(O/'measurements.json',canonical(q));put(O/'summary.json',canonical(out));print(out,sim,nat,checked,flush=True)
if __name__=='__main__':run()

