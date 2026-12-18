from pathlib import Path
import hashlib,json,os,sys
from collections import Counter,defaultdict
import numpy as np
from geometry_check import strong_edges
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/car-evidence-crosscheck';L=Path(os.environ['LOCALAPPDATA'])
sys.path[:0]=[str(R/'bay_anchor'),str(R/'bay_heatmap')]
from anchor_data import LAB,data_for
from math_bay import grid,label,zone_mask,matches
from bisect import bisect_left,bisect_right
F=L/'ParkingExternalVacancyEVC01/frozen.json';INDEX=LAB/'bridge/images.json'
PINS={'pucpr':'1a08a39c53e2c8eed19a54edd4e2d91135e8632e859786b5c26b829774127f4c','ufpr04':'6a3831bb5af85685942cd4a018e3dcef1ccca2043f870f8f7d6f2b571308e977'}
def dump(p,obj):p.write_bytes((json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n').encode())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs():
    assert sha(F)=='178561f1a126e92b4d088479c510515abe2e46c40fa43d458d791c080a678f7c' and sha(INDEX)=='56adf6bfb584ae82b0afc871a358b8ba8e4a95ddec891064b77f986eed93e3a2'
    return json.loads(F.read_bytes()),json.loads(INDEX.read_bytes())
def spot_ref(B,ref):
    p=grid((B[:,:2]+B[:,2:])/2,(720,1280));gt=label(ref,(720,1280));ix=np.flatnonzero(zone_mask(p,ref[0],(720,1280)))
    out={int(i):'unmatched' for i in ix}
    for m,j in matches(p[ix],gt):out[int(ix[m])]='occupied' if gt[j,3] else 'vacant'
    return out
def note(q,u,id,obs,past,future):
    q['issued']+=1;u['all'].add(id)
    if not obs[0]:q['outside_car']+=1;return
    q['inside_car']+=1;q['box_witness']+=int(obs[1]);q['polygon_witness']+=int(obs[2]);q['same_photo']+=int(obs[3])
    if obs[3]:u['same_photo'].add(id)
    q['prior_three' if past>=3 else 'prior_one_two' if past else 'prior_zero']+=1
    q['future_three']+=int(future>=3);q['prior_or_future_three']+=int(past+future>=3)
    if past>=3:u['prior_three'].add(id)
    if obs[3] and past>=3:q['same_and_prior_three']+=1
def run():
    frozen,index=inputs();result={}
    for g,z in frozen.items():
        ix=[r for r in index if r['source']==g];rows={str(r['uid']):r for r in z['rows']};keys=[(None,0,str(r['key']),1) for r in ix];cc,h=data_for(g,keys,'cars');ss,sh=data_for(g,keys,'spots');assert h==PINS[g] and len(ix)==256
        B=np.asarray(z['anchors'])*[1280,720,1280,720];frames={};history=[set() for _ in B]
        for r in ix:
            k=str(r['key']);day=tuple(r['date'])
            if k not in cc:continue
            v=strong_edges(B,cc[k][1],cc[k][0]);frames[k]=v
            for i in np.where(v[:,3])[0]:history[i].add(day)
        days=[sorted(x) for x in history];counts=defaultdict(Counter);unique=defaultdict(lambda:defaultdict(set));outside=0
        for k,row in rows.items():
            if k not in ss or k not in frames:continue
            d=tuple(row['day']);sp=spot_ref(B,ss[k])
            for a in row['V']:
                if a not in sp:outside+=1;continue
                tag=sp[a];past=bisect_left(days[a],d);future=len(days[a])-bisect_right(days[a],d)
                note(counts[tag],unique[tag],a,frames[k][a],past,future)
        result[g]=dict(photos=len(frames),test=len(rows),anchors=len(B),outside_spot=outside,car_sha=h,spot_sha=sh,groups={k:dict(v,distinct={tag:len(inds) for tag,inds in unique[k].items()}) for k,v in counts.items()})
    q=result['ufpr04']['groups']['unmatched'];crit=[q['issued']==2547,q['inside_car']>=.9*q['issued'],q['prior_three']>=.5*q['inside_car'],q['same_photo']>=10,q['distinct'].get('prior_three',0)>=10,sum(r['photos'] for r in result.values())==512]
    return dict(sites=result,criteria_before_audit=crit)
if __name__=='__main__':
    ans=run();dump(O/'results.json',ans);print(ans)

