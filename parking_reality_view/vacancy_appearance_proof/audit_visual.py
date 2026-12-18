"""Rebuild decision crops from the public JPGs with a separate implementation, then score each update."""
import sys,json,cv2,numpy as np
from collections import defaultdict,Counter
from itertools import combinations
from pathlib import Path
from vep_io import ancestors,P,O,C,prior,dump,sha
ancestors()
from blackout_io import get_frames
from paths import models
import importlib.util
spec=importlib.util.spec_from_file_location('gat01_independent_audit',P.parent/'anchor_transfer'/'audit.py')
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
independently,refassign=g.independently,g.refs
from parking_refs import load
from parking_detect import DEFAULT
def feat(mat,box):
    h,w=mat.shape;l,t,r,b=box
    x0=max(0,int(np.floor((.85*l+.15*r)*w+1.e-11)));x1=min(w,int(np.ceil((.15*l+.85*r)*w-1.e-11)))
    y0=max(0,int(np.floor((.85*t+.15*b)*h+1.e-11)));y1=min(h,int(np.ceil((.15*t+.85*b)*h-1.e-11)))
    # Match IEEE corner rounding of the registered implementation if mathematically on an integer.
    for j,(a,pair,side) in enumerate(((w,(l,r),-1),(w,(l,r),1),(h,(t,b),-1),(h,(t,b),1))):
        q=a*((pair[0]+pair[1])*.5+side*.35*(pair[1]-pair[0]))
        if abs(q-round(q))<1.e-9:
            eq=(pair[0]+pair[1])*.5*a+side*(.35*(pair[1]-pair[0])*a)
            val=int(np.floor(eq)) if side==-1 else int(np.ceil(eq))
            if j==0:x0=max(0,val)
            elif j==1:x1=min(w,val)
            elif j==2:y0=max(0,val)
            else:y1=min(h,val)
    v=cv2.resize(mat[y0:y1,x0:x1],(12,8),interpolation=cv2.INTER_AREA).flatten().astype(float);v=v-np.quantile(v,.5)
    return np.clip(v/max(8,np.quantile(np.abs(v),.5)),-3,3)
def main():
    cv2.setNumThreads(1);po=prior();md=models();frames=get_frames();train=set(frames['fit_days']);links=defaultdict(list);coords={}
    f=C/'frozen.json';sealed=json.loads(f.read_bytes());actual={(r['c'],r['d'],r['t'],r['i']):r for r in sealed['rows']}
    for tri in ('1-2-3','4-5-6','7-8-9'):
        m=md[tri];coords.update({int(k):bb for k,bb in m['locations'].items()})
        for a,b in combinations(m['views'],2):
            s=sorted((i,j) for (ca,i),(cb,j) in m['retained'] if (ca,cb)==(a,b))
            def points(k):
                b=np.asarray(coords[k]);return (b[:,:2]+b[:,2:])/2
            for kind,pr in [('S',s),('A',independently(points(a),points(b),s,'A'))]:
                for i,j in pr:links[a,i].append((b,j,kind));links[b,j].append((a,i,kind))
    jobs={};positions=defaultdict(set);uses=defaultdict(set);tags={}
    for r in po['rows']:
        c,day,t=r['c'],r['day'],r['t']
        for i,old in enumerate(r['pred']['H']):
            if old=='1' and r['pred']['A'][i]=='0':
                rows=[]
                for b,j,kind in links[c,i]:
                    if str(b) in r['peer_lags']:
                        g=r['peer_lags'][str(b)];obs=(b,day,t-g,j);rows.append(obs);positions[b].add(j);uses[b,day,t-g].add(j)
                assert rows;jobs[c,day,t,i]=rows
    assert set(jobs)==set(actual)
    for k,v in frames['cameras'].items():
        for r in v['frames']:
            if r['day'] in train:tags[int(k),r['day'],r['minute']]={i for i,_ in r['hits']}
    by=defaultdict(list);qfeat={};n_train=0
    for k,indices in positions.items():
        for file in (DEFAULT/f'camera{k}').rglob('*.jpg'):
            d,h,m,s=file.stem.split('_');t=int(h)*60+int(m);ids=indices if d in train else uses.get((k,d,t),set())
            if not ids:continue
            gray=cv2.imdecode(np.frombuffer(file.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
            for j in ids:
                v=feat(gray,coords[k][j])
                if d in train:by[k,j,d,int(j in tags[k,d,t])].append(v);n_train+=1
                else:qfeat[k,d,t,j]=v
    prof=defaultdict(list)
    for (k,j,d,s),v in by.items():
        if len(v)>=2:prof[k,j,s].append(np.quantile(np.stack(v),.5,axis=0))
    answer={}
    for (k,d,t,j),q in qfeat.items():
        cost=[]
        for s in (0,1):
            pp=prof[k,j,s]
            if len(pp)<3:break
            each=sorted(float(np.sum(np.abs(q-x))/96.) for x in pp);cost.append(each[1])
        answer[k,d,t,j]=(len(cost)==2 and cost[0]<.75*cost[1],len(cost)==2)
    for a,gates in jobs.items():
        assert all(answer[z][0] for z in gates)==actual[a]['v'] and all(answer[z][1] for z in gates)==actual[a]['eligible'],a
    ref,truth=load();matched={}
    for k,bb in coords.items():
        b=np.asarray(bb);matched[k]=refassign((b[:,:2]+b[:,2:])/2,ref[k])[0]
    sums=defaultdict(Counter);unknown=0
    for key,v in actual.items():
        c,d,t,i=key
        if i not in matched[c] or (c,d,t) not in truth:unknown+=1;continue
        isocc=truth[c,d,t][matched[c][i]]
        for nm,allow in [('V',v['v']),('A',True),('Q',v['q'])]:sums[nm][('allow_' if allow else 'hold_')+('occupied' if isocc else 'vacant')]+=1
    res=json.loads((O/'results.json').read_bytes());assert sha(f)==res['frozen_sha256']
    for meth,tab in sums.items():
        for k,v in tab.items():assert res['detail']['all'][meth][k]==v
    assert res['counts']['unscored']==unknown
    out=dict(verified_decisions=len(jobs),source_queries=len(qfeat),reextracted_training_crops=n_train,mismatches=0);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()
