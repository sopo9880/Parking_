from collections import defaultdict
from itertools import combinations
import sys
from blackout_io import P,L,get_frames,dump,sha
sys.path.insert(0,str(P.parent/'anchor_transfer'))
from transfer import xy,propose
from paths import models
from causal import last,estimate
TRIOS=[(1,2,3),(4,5,6),(7,8,9)]
def links_for(tri,m):
    links={c:defaultdict(list) for c in tri};sizes={c:len(m['locations'][str(c)]) for c in tri}
    for a,b in combinations(tri,2):
        ss=sorted((i,j) for (s,i),(t,j) in m['retained'] if (s,t)==(a,b))
        aa=propose(xy(m['locations'][str(a)]),xy(m['locations'][str(b)]),ss,'A')
        for kind,pairs in [('S',ss),('A',aa)]:
            for i,j in pairs:
                links[a][i].append((b,j,kind));links[b][j].append((a,i,kind))
    return links,sizes
def main():
    md=models();f=get_frames();days=sorted(f['test_days']);assert len(days)==8 and len(f['fit_days'])==15 and max(f['fit_days'])<min(days)
    times=defaultdict(dict)
    for k,v in f['cameras'].items():
        for z in v['frames']:
            if z['day'] in days:times[int(k),z['day']][z['minute']]={i for i,_ in z['hits']}
    rows=[];skip=0
    for tri in TRIOS:
        m=md['-'.join(map(str,tri))];links,sizes=links_for(tri,m)
        for c in tri:
            for day in days:
                for t in sorted(times[c,day]):
                    old=last(times[c,day],t-30)
                    if old is None:skip+=1;continue
                    fresh={k:last(times[k,day],t,5) for k in tri if k!=c}
                    obs={k:v[1] for k,v in fresh.items() if v is not None}
                    assert old[0]<=t-30 and all(0<=t-v[0]<=5 for v in fresh.values() if v is not None)
                    pred=estimate(sizes[c],old[1],obs,links[c],sizes)
                    rows.append(dict(c=c,day=day,t=t,h=t-old[0],peer_lags={k:t-v[0] for k,v in fresh.items() if v is not None},pred={k:''.join(map(str,vals)) for k,vals in pred.items()}))
    L.mkdir(exist_ok=True);file=L/'frozen.json';dump(file,dict(skipped=skip,rows=rows));(L/'seal.txt').write_text(sha(file),encoding='ascii');print('SEALED',len(rows),skip,sha(file))
if __name__=='__main__':main()
