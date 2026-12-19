"""Independent-site DLP annotations as simulated sensor packets, not pixels or a physical deployment."""
from engine import *
from collections import Counter
import os,json,hashlib
HOME=Path(os.environ['LOCALAPPDATA']);O=ROOT/'reports'/'integrated-observer'
def run():
    src=HOME/'ParkingTimeReplication20261217';other=ROOT/'reports/time-replication'
    res=[]
    for sn in (13,17,23):
        f=src/f'local-scene-{sn:02d}.npz'
        with np.load(f,allow_pickle=False) as z:
            x,q=z['x'],z['q'];hd=hashlib.sha256()
            for k,a in [('q',q),('x',x)]:
                a=np.ascontiguousarray(a);hd.update(f'{k} {a.shape} {a.dtype.str}'.encode());hd.update(a.tobytes())
            assert hd.hexdigest()==str(z['fingerprint'])
            pins=z['pins'].tolist();assert any([v for _,v in sorted(json.loads(p.read_bytes()).get('scenes',{}).get(str(sn),{}).get('inputs',{}).items())]==pins for p in other.glob('*-seal.json'))
        e=Panel();rng=np.random.default_rng(20261219+sn);last={};stats=Counter();scale=7
        mid=np.nanmedian(x[0],axis=0);scale_pos=lambda k:(k-mid)*scale+[600,360]
        for t in range(160):
            idx=np.where(np.isfinite(x[t]).all(axis=1))[0];idx=rng.permutation(idx)
            cc=scale_pos(x[t,idx]);b=[[u-12,v-12,u+12,v,1.,2.] for u,v in cc];o=e.step(t*.2,b,(720,1200))
            ids=[k for k,state,_,_ in o['tracks'] if state=='observed'];assert len(ids)==len(idx)
            for j,k in zip(idx,ids):
                if k in last:stats['comparable_links']+=1;stats['same_reference_vehicle']+=int(last[k]==j)
                last[k]=j
            for j,(_,_,beh,prior) in zip(idx,[a for a in o['tracks'] if a[1]=='observed']):
                if t<4 or not np.isfinite(x[t-4,j]).all():continue
                dist=np.linalg.norm(x[t,j]-x[t-4,j])
                if beh=='stationary':stats['classified_still']+=1;stats['still_under_half_annotation_unit']+=int(dist<=.5)
                if beh=='through':stats['classified_through']+=1;stats['through_over_one_annotation_unit']+=int(dist>=1)
            if t==99:before=set(e.route);stable={p for p,v in e.stop.items() if len(v)>=2}
            if t>=100:
                for pt,j in zip(cc,idx):
                    k=cell(pt[0]/1200,pt[1]/720);d=np.linalg.norm(x[t,j]-x[t-4,j])
                    if k in before:stats['held_route_visits']+=1;stats['held_route_motion_over_one']+=int(d>=1)
                    if k in stable:stats['held_stop_visits']+=1;stats['held_stop_still_under_half']+=int(d<=.5)
        res.append(dict(scene=sn,synthetic_steps=160,tracking_space=dict(stats),cells=e.summary()))
    (O/'public-trajectories.json').write_text(json.dumps(res,indent=1)+'\n',encoding='utf8')
if __name__=='__main__':run()

