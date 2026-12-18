"""Synthetic timing instrument: observation and privileged timing truth returned separately."""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.append(str(ROOT/'snapshot_coherence'))
from data import np,traffic,original,geometry,h,read,dump,private,N
from brackets import solver,MODES
OUT=ROOT/'reports'/'clock-brackets'
STAGES={'dev':(1,2,10,11),'test':(12,14,16,22,26,30),'june':tuple(range(3,10))}
REGIMES=('normal','back','ahead','queue','bounce','echo_gap','sparse')
QS=np.arange(20,N)*10+8 # one subunit = 20ms, one tick = 200ms
def network(sn,regime):
    ev,ref=traffic(sn,'jitter');rng=np.random.default_rng([74851,sn])
    # Random local monotonic sequence space; solver never uses ordinal differences.
    orders=[np.cumsum(rng.integers(1,100,2*(N*10+100)))+int(rng.integers(5000,50000)) for c in range(3)]
    def offset(w,c):
        if c!=1:return 0
        if regime in ('back','echo_gap','sparse') and w>=4500:return -40
        if regime=='ahead' and w>=4500:return 40
        if regime=='bounce' and w>1000 and 0<=w%1000<21:return -40
        return 0
    frames=[];probes=[]
    for a,c,_,key in ev:
        w=ref[key]*10;j=int(rng.integers(0,6));arrival=a*10+j
        if regime=='queue' and c==1 and w>=4500:arrival+=40
        frames.append((arrival,c,w+offset(w,c),int(orders[c][w*2]),key))
    for c in range(3):
        for tick in range(0,N,9 if regime=='sparse' else 3):
            s=tick*10+c;front=int(rng.integers(1,5));back=int(rng.integers(1,5))
            if regime=='queue' and c==1 and s>=4500:back+=18
            if regime=='echo_gap' and c==1 and 4300<=s<5250:continue
            w=s+front;r=w+back
            probes.append((r,c,s,w+offset(w,c),int(orders[c][2*w+1])))
    return frames,probes,ref
def seal(stage):
    private().mkdir(exist_ok=True,parents=True)
    z={}
    for sn in STAGES[stage]:
        rr={}
        for regime in REGIMES:
            fr,pr,_=network(sn,regime)
            a=np.asarray([[d[m] or (-1,-1,-1) for m in MODES] for d in solver(fr,pr,QS.tolist())],np.int32)
            rr[regime]=h(a.tobytes())
            file=private()/f'ct-{sn}-{regime}.npy'
            if file.exists():assert np.array_equal(a,np.load(file))
            else:np.save(file,a)
        z[str(sn)]=rr
    p=OUT/f'{stage}-seal.json';j={'scenes':z,'code':{n:h((HERE/n).read_bytes().replace(b'\r\n',b'\n')) for n in ('brackets.py','fixture.py','score.py','oracle.py','PROTOCOL_ko.md')},'parent':{n:h((ROOT/'snapshot_coherence'/n).read_bytes().replace(b'\r\n',b'\n')) for n in ('snap.py','data.py')}}
    if p.exists():assert read(p)==j
    else:dump(p,j)
if __name__=='__main__':
    for st in sys.argv[1:]:seal(st)
