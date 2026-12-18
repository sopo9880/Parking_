"""Recompute every bit independently with integer masks and direct filtering on source times."""
import collections,json,sys
from itertools import combinations
from blackout_io import P,O,L,sha,dump,get_frames
sys.path.insert(0,str(P.parent/'anchor_transfer'))
from audit import independently,refs as refassign
from paths import models
import numpy as np
sys.path.insert(0,str(P.parent/'clock_geometry'));from parking_refs import load

def main():
    md=models();f=get_frames();boxes,truth=load();fr=L/'frozen.json';raw=json.loads(fr.read_bytes());res=json.loads((O/'results.json').read_bytes());assert sha(fr)==res['frozen_sha256']
    data={(r['c'],r['day'],r['t']):r for r in raw['rows']};obs=collections.defaultdict(dict)
    for k,c in f['cameras'].items():
        for row in c['frames']:
            if row['day'] in f['test_days']:obs[int(k),row['day']][row['minute']]=sum(1<<i for i in {int(i) for i,_ in row['hits']})
    conf=collections.defaultdict(collections.Counter);changes=collections.defaultdict(collections.Counter);n=0;bits=0;uns=0;unknown=0;seen=0
    for tri in [(1,2,3),(4,5,6),(7,8,9)]:
        m=md['-'.join(map(str,tri))];p={int(k):np.array([[(l+r)/2,(t+b)/2] for l,t,r,b in z]) for k,z in m['locations'].items()}
        maps={c:collections.defaultdict(list) for c in tri};refs={c:refassign(p[c],boxes[c])[0] for c in tri}
        for a,b in combinations(tri,2):
            seed=sorted((i,j) for (s,i),(t,j) in m['retained'] if (s,t)==(a,b))
            for source,edges in [('S',seed),('A',independently(p[a],p[b],seed,'A'))]:
                for i,j in edges:maps[a][i].append((b,j,source));maps[b][j].append((a,i,source))
        for c in tri:
            for day in f['test_days']:
                for t in obs[c,day]:
                    past=[v for v in obs[c,day] if v+30<=t]
                    if not past:uns+=1;continue
                    n+=1;row=data[c,day,t];assert row['h']==t-max(past);hmask=obs[c,day][max(past)];peers={}
                    for s in set(tri)-{c}:
                        pp=[v for v in obs[s,day] if 0<=t-v<=5]
                        if pp:peers[s]=obs[s,day][max(pp)]
                    expected={k:[] for k in 'HSACN'};labels=truth.get((c,day,t))
                    for i in range(len(p[c])):
                        old=hmask>>i&1
                        for meth in expected:
                            used=[(cam,j) for cam,j,kind in maps[c].get(i,[]) if cam in peers and meth!='H' and (meth!='S' or kind=='S')]
                            vals={peers[cam]>>((j+(meth=='N'))%len(p[cam]))&1 for cam,j in used}
                            ans=next(iter(vals)) if len(vals)==1 else old
                            if meth=='C':ans=max(old,ans)
                            expected[meth].append(str(ans));bits+=1
                            if labels is None or i not in refs[c]:continue
                            y=labels[refs[c][i]];ct=('tn','fp','fn','tp')[2*y+ans];conf[meth][ct]+=1
                            if ans!=old:changes[meth][('positive_' if ans else 'negative_')+('fix' if ans==y else 'harm')]+=1
                        if labels is not None:
                            if i in refs[c]:seen+=1
                            else:unknown+=1
                    assert all(''.join(x)==row['pred'][k] for k,x in expected.items())
    assert len(data)==n and uns==raw['skipped'] and unknown==res['coverage']['unmatched_anchor_times']
    for k,c in conf.items():assert c==collections.Counter(res['counts']['all'][k]) and changes[k]==collections.Counter(res['updates'].get(k,{}))
    out=dict(predicted_bits=bits,initialized_frames=n,uninitialized_frames=uns,scored_anchor_times=seen,unmapped_anchor_times=unknown,mismatches=0)
    dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()
