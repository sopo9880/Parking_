"""Only the scorer opens DLP-derived centres. Public outputs omit source records."""
from pathlib import Path
import sys,os,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'reports'/'snapshot-coherence'
STAGES={'dev':(1,2,10,11),'test':(13,15,17,18,19,20,23,24,25,27,28,29),'june':tuple(range(3,10)),'reserve':(12,14,16,22,26,30)}
REGIMES=('steady','jitter','burst','outage','clock')
N=900
def h(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=1,sort_keys=True)+'\n',encoding='utf-8')
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':')).encode()
def private():return Path(os.environ['SNAP_STORE'])
def original(sn):
    for env in ('TR_CACHE','DW_CACHE'):
        p=Path(os.environ[env])/f'local-scene-{sn:02d}.npz'
        if p.is_file():break
    with np.load(p,allow_pickle=False) as z:
        x,q=z['x'],z['q']
        hh=hashlib.sha256()
        for k,v in [('q',q),('x',x)]:
            a=np.ascontiguousarray(v);hh.update(f'{k} {a.shape} {a.dtype.str}'.encode());hh.update(a.tobytes())
        assert hh.hexdigest()==str(z['fingerprint'])
        for sub in ('time-replication','dual-witness'):
            for f in (ROOT/'reports'/sub).glob('*-seal.json'):
                scenes=read(f).get('scenes',{})
                pins=scenes.get(str(sn),{}).get('inputs',{})
                if pins and [pins[k] for k in sorted(pins)]==z['pins'].tolist():
                    assert len(x)>=N+3
                    return x[:N+3],hh.hexdigest()
    raise ValueError('source pins do not match')
def traffic(sn,regime,n=N):
    # Same underlying network perturbations for clock/jitter comparison.
    ix=REGIMES.index('jitter' if regime=='clock' else regime)
    rng=np.random.default_rng([81341,sn,ix]);stamps=np.arange(n)
    keys=rng.permutation(3*n)+10000; events=[]; truth={}
    for cam in range(3):
        lag=rng.integers(0,3,n);keep=rng.random(n)>.02
        if regime!='steady':
            lag=rng.integers(0,4,n)+cam*(stamps//40%2)
            spikes=rng.random(n)<.12;lag[spikes]+=rng.integers(3,9,spikes.sum())
            keep=rng.random(n)>(.22 if regime=='burst' else .07)
        if regime in ('burst','outage'):
            for start in rng.integers(20,n-30,12 if regime=='burst' else 3):
                keep[start:start+(5 if regime=='burst' else 25)]=False
        if regime=='outage' and cam==1:keep[n//2:n//2+70]=False
        for t in np.flatnonzero(keep):
            delta=-4 if regime=='clock' and cam==1 and t>=n//2 else 0
            key=int(keys[cam*n+t]);events.append((int(t+lag[t]),cam,int(t+delta),key));truth[key]=int(t)
    return events,truth
def geometry(x,sn):
    # Ideal pre-registered common ground; camera-specific visibility, mild center noise.
    first=x[0,np.isfinite(x[0,:,0]),0];low,hi=np.quantile(first,[.01,.99]);width=hi-low
    bounds=[(low+width*a,low+width*b) for a,b in ((-.1,.61),(.18,.85),(.43,1.1))]
    rng=np.random.default_rng([19313,sn]);views=[]
    for a,b in bounds:
        y=x+rng.normal(0,.075,x.shape)
        y[(x[:,:,0]<a)|(x[:,:,0]>b)|(rng.random(x.shape[:2])<.015)]=np.nan
        views.append(y)
    return np.asarray(views),bounds
