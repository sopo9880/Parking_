import sys,cv2,numpy as np,json,hashlib
from collections import defaultdict
from pathlib import Path
from vep_io import P,C,sha,dump,prior
# Do not import the annotation reader.
sys.path.insert(0,str(P.parent/'peer_blackout'));sys.path.insert(0,str(P.parent/'anchor_transfer'))
from blackout_io import get_frames
from paths import models
from transfer import xy,propose
from itertools import combinations
from appearance import feature,profiles,corroborate
SOURCE='4979c501e6bc7a9ded5d74edb166ed51b86d1306ec2b3714a46aae06d8cda9bc'
ROOT=Path.home()/'OneDrive'/'Desktop'/'parking_slot_engine'/'user_data'/'datasets'/'metapklot_cnr'/'upstream_full'/'CNRPark-EXT'

def paths():
    files=[]
    for k in range(1,10):
        for f in (ROOT/f'camera{k}').rglob('*.jpg'):
            day,h,m,s=f.stem.split('_');assert int(s)==0
            files.append((day,int(h)*60+int(m),k,f))
    assert len(files)==4073 and len({x[:3] for x in files})==4073
    return sorted(files)

def connections(m):
    out=defaultdict(list)
    for a,b in combinations(m['views'],2):
        seed=sorted((i,j) for (s,i),(t,j) in m['retained'] if (a,b)==(s,t))
        extra=propose(xy(m['locations'][str(a)]),xy(m['locations'][str(b)]),seed,'A')
        for kind,pairs in [('S',seed),('A',extra)]:
            for i,j in pairs:out[a,i].append((b,j,kind));out[b,j].append((a,i,kind))
    return out

def main():
    cv2.setNumThreads(1);md=models();frames=get_frames();po=prior();trips=['1-2-3','4-5-6','7-8-9'];coords={int(k):v for key in trips for k,v in md[key]['locations'].items()}
    links={k:v for key in trips for k,v in connections(md[key]).items()};training=set(frames['fit_days']);evaldays=set(frames['test_days'])
    hits={(int(k),r['day'],r['minute']):{i for i,_ in r['hits']} for k,cam in frames['cameras'].items() for r in cam['frames']}
    hh=hashlib.sha256();feat={};dates=defaultdict(list)
    for day,t,k,f in paths():
        raw=f.read_bytes();hh.update(str((day,t,k)).encode()+hashlib.sha256(raw).digest());im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
        assert im.shape==(750,1000) and (k,day,t) in hits
        feat[k,day,t]=np.stack([feature(im,bb) for bb in coords[k]])
        if day in training:dates[k].append((day,t))
    assert hh.hexdigest()==SOURCE and len(feat)==4073
    daily={}
    for k in coords:
        d=dates[k];mat=np.stack([feat[k,day,t] for day,t in d])
        for i in range(len(coords[k])):
            h=np.array([int(i in hits[k,day,t]) for day,t in d]);daily[k,i]=profiles(mat[:,i,:],h,[day for day,t in d])
    time_cache={};cand=[];ab=0
    for r in po['rows']:
        c,d,t=r['c'],r['day'],r['t'];assert d in evaldays
        for i,(h,a) in enumerate(zip(r['pred']['H'],r['pred']['A'])):
            if h!='1' or a!='0':continue
            peers=[]
            for k,j,kind in links.get((c,i),[]):
                if str(k) not in r['peer_lags']:continue
                lag=r['peer_lags'][str(k)];assert k!=c and 0<=lag<=5 and j not in hits[k,d,t-lag]
                key=(k,d,t-lag,j)
                if key not in time_cache:time_cache[key]=corroborate(feat[k,d,t-lag][j],daily[k,j])
                ok,dist=time_cache[key];peers.append([lag,kind,ok,dist])
            assert peers
            cand.append(dict(c=c,d=d,t=t,i=i,v=all(v[2] for v in peers),eligible=all(v[3] is not None for v in peers),
                q=False,lag=max(v[0] for v in peers),nS=sum(v[1]=='S' for v in peers)))
    for k in range(1,10):
        cand_k=[r for r in cand if r['c']==k];q=sum(r['v'] for r in cand_k)
        for r in sorted(cand_k,key=lambda z:(z['lag'],-z['nS'],z['d'],z['t'],z['i']))[:q]:r['q']=True
    C.mkdir(exist_ok=True);out=C/'frozen.json';dump(out,dict(rows=cand,images=len(feat),source_sha=hh.hexdigest(),profiles=len(daily),eligible_profiles=sum(min(map(len,v))>=3 for v in daily.values()),peer_crops=len(time_cache)))
    (C/'seal.txt').write_text(sha(out),encoding='ascii');print('SEALED',sha(out),'images',len(feat),'candidates',len(cand),'accepted',sum(r['v'] for r in cand))
if __name__=='__main__':main()
