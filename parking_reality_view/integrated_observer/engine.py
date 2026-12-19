"""Causal image-plane evidence. No ground truth, no site-specific parameters, no count adjustment."""
from collections import Counter, defaultdict, deque
from pathlib import Path
import importlib.util,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
match=module('ieo_association',ROOT/'study-aisle-count/motion.py').match
snap=module('ieo_snap',ROOT/'snapshot_coherence/snap.py')
def cell(x,y):return min(15,max(0,int(16*x))),min(11,max(0,int(12*y)))
class Panel:
    def __init__(self):
        self.last=-1;self.live={};self.next=0;self.stop=defaultdict(set);self.route=set();self.stats=Counter()
    def blank(self,why):
        self.stats['guard_'+why]+=1
        return dict(state='unknown',detections=None,tracks=[],cause=why)
    def step(self,t,imgrows,hw,*,arrived=None):
        if t<=self.last:return self.blank('order')
        if arrived is not None and (arrived<t or arrived-t>1):return self.blank('late')
        if self.last>=0 and t-self.last>1:self.stats['clock_gaps']+=1
        self.last=t
        old=[k for k,z in self.live.items() if t-z['t']>2.5]
        for k in old:del self.live[k]
        self.stats['expired']+=len(old)
        if imgrows is None:return self.blank('missing_input')
        if len(imgrows)==0:return self.blank('no_detection')
        a=np.asarray(imgrows,float).reshape(-1,6);h,w=hw
        if not np.isfinite(a).all() or np.any(a[:,2:4]<=a[:,:2]):raise ValueError('invalid observation')
        ids=list(self.live);pairs=match([self.live[k]['row'] for k in ids],a,.75)
        inv={j:ids[i] for i,j in pairs.items()};tracks=[]
        for j,r in enumerate(a):
            k=inv.get(j);c=np.array([(r[0]+r[2])/(2*w),r[3]/h]);p=cell(*c)
            if k is None:
                k=self.next;self.next+=1
                self.live[k]=dict(path=deque(maxlen=9),t=t,row=r);self.stats['births']+=1
            else:
                gap=t-self.live[k]['t'];self.stats['links']+=1
                if gap>0.51:self.stats['relinks']+=1;self.live[k]['path'].clear()
            z=self.live[k];z.update(t=t,row=r);z['path'].append((t,c,float(max((r[2]-r[0])/w,(r[3]-r[1])/h,1.e-9))))
            label='unknown';known_before=p in self.route or len(self.stop[p])>=2
            if len(z['path'])>=5:
                q=list(z['path'])[-5:];v=np.array([x[1] for x in q]);s=np.median([x[2] for x in q])
                if max(np.linalg.norm(v-v[0],axis=1))<=.10*s:
                    label='stationary';self.stop[p].add(k)
                else:
                    l=v[2]-v[0];u=v[-1]-v[2];n,m=np.linalg.norm(l),np.linalg.norm(u)
                    if min(n,m)>=.12*s and l@u>=.88*n*m:
                        label='through';self.route.add(cell(*v[2]))
                    else:label='motion_uncertain'
            self.stats['behavior_'+label]+=1;self.stats['mapped_prior' if known_before else 'not_mapped_prior']+=1
            self.stats['observations']+=1
            tracks.append((k,'observed',label,'estimated' if known_before else 'unknown'))
        for k in set(ids)-set(inv.values()):
            tracks.append((k,'estimated','unknown','unknown'));self.stats['memory_only']+=1
        return dict(state='observed',detections=len(a),tracks=tracks)
    def summary(self):
        s=dict(self.stats);s.update(route_cells=len(self.route),repeat_stop_cells=sum(len(v)>=2 for v in self.stop.values()),unknown_cells=192-len(self.route|{p for p,v in self.stop.items() if len(v)>=2}),all_cells=192)
        return s
def joint(stamps,states):
    if len(stamps)!=3 or len(states)!=3 or any(v!='observed' for v in states):return 'unknown'
    if any(not np.isfinite(v) for v in stamps):return 'unknown'
    # Same recording timestamp only; this does NOT certify independent camera clocks.
    return 'observed' if snap.choose([[(v,None)] for v in stamps],'E') else 'unknown'
CAPABILITIES=dict(cross_camera_identity='disabled',facility_unique_count='unverified',empty_bay='unverified',physical_geometry='unverified',absolute_synchrony='unverified')

