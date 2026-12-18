"""Independent nested path comparison with scalar geometry and separate reference assignment."""
import json,sys
from itertools import combinations
from collections import Counter,defaultdict
from shared import C,P,OUT,sha,dump
sys.path.insert(0,str(P.parent/'anchor_transfer'))
from audit import independently,refs as independent_refs
from paths import models
import numpy as np
sys.path.insert(0,str(P.parent/'clock_geometry'));from parking_refs import load

def aud(model):
    cams=model['views'];pts={int(k):np.asarray([[(l+r)/2,(t+b)/2] for l,t,r,b in vv]) for k,vv in model['locations'].items()}
    allrows={};dirs={}
    for a,b in combinations(cams,2):
        ss={(i,j) for (s,i),(t,j) in model['retained'] if (s,t)==(a,b)}
        aa=independently(pts[a],pts[b],sorted(ss),'A')
        edges=[(i,j,'S') for i,j in ss]+[(i,j,'A') for i,j in aa]
        dirs[a,b]=edges;dirs[b,a]=[(j,i,k) for i,j,k in edges]
        rk={}
        if aa:
            x,y=pts[a],pts[b];u,v=np.array(sorted(ss)).T
            def err(x,y,u,v,i,j):
                aligned=np.column_stack((x[u],np.ones(len(u))))
                pred=np.r_[x[i],1]@np.linalg.pinv(aligned)@y[v]
                return np.linalg.norm(pred-y[j])/min(np.linalg.norm(pos-y[j]) for k,pos in enumerate(y) if k!=j)
            rk={(i,j):max(err(x,y,u,v,i,j),err(y,x,v,u,j,i)) for i,j in aa}
        allrows[a,b]=(ss,aa,rk)
    for (a,b),(ss,aa,rk) in allrows.items():
        c=next(n for n in cams if n not in (a,b));l=dirs[a,c];r=dirs[c,b];nn=len(pts[c])
        ways={m:set() for m in 'DQWGNE'}
        ways['D']={(i,j,-1,-1) for i,j in aa}
        di={i for i,j in ss|aa};dj={j for i,j in ss|aa}
        for i,k,h1 in l:
            for h,j,h2 in r:
                temporal='S' in (h1,h2)
                if (i,j) in aa:
                    if k==h:
                        ways['G'].add((i,j,k,h))
                        if temporal:ways['W'].add((i,j,k,h))
                    if (k+1)%nn==h and temporal:ways['N'].add((i,j,k,h))
                elif i not in di and j not in dj and k==h and temporal:ways['E'].add((i,j,k,h))
        ways['Q']={(i,j,-1,-1) for i,j in sorted(aa,key=lambda p:(rk[p],p))[:len(ways['W'])]}
        why=Counter()
        for i,j in aa:
            x={k for ii,k,_ in l if ii==i};y={h for h,jj,_ in r if jj==j}
            name='neither_leg' if not x and not y else 'one_leg' if not x or not y else 'disagree' if not x&y else 'affine_only' if not any(ii==i and jj==j for ii,jj,k,h in ways['W']) else 'temporal_witness'
            why[name]+=1
        yield a,b,c,ways,why,pts

def main():
    f=C/'frozen.json';res=json.loads((OUT/'results.json').read_bytes());assert sha(f)==res['frozen_sha256']
    data={(v['a'],v['b'],v['c']):v for v in json.loads(f.read_bytes())}
    sums={(v['a'],v['b'],v['c']):v for v in res['pairs']}
    boxes,_=load();ref={};why={'primary':Counter(),'all':Counter()};sets=0;num=0
    for m in models().values():
        for a,b,c,ways,lost,pts in aud(m):
            for k in (a,b,c):
                if k not in ref:ref[k]=independent_refs(pts[k],boxes[k])[0]
            actual=data[a,b,c];row=sums[a,b,c]
            why['all'].update(lost)
            if actual['primary']:why['primary'].update(lost)
            for mode,pred in ways.items():
                assert pred=={tuple(i) for i in actual['choices'][mode]};sets+=1;num+=len(pred)
                ends=Counter();third=Counter()
                for i,j,k,h in pred:
                    u,v=ref[a].get(i),ref[b].get(j)
                    ends['unverified' if u is None or v is None else ('same' if u==v else 'different')]+=1
                    if k<0:third['absent']+=1;continue
                    obs=(u,v,ref[c].get(k),ref[c].get(h));tested=[z for z in obs if z is not None]
                    third['different' if len(set(tested))>1 else 'same' if len(tested)==4 else 'unverified']+=1
                for kk in ('same','different','unverified','absent'):
                    for coll,name in ((ends,'end_'),(third,'third_')):assert coll[kk]==row['by'][mode].get(name+kk,0)
    out=dict(prediction_sets=sets,records=num,mismatches=0,why_direct_not_confirmed={k:dict(v) for k,v in why.items()});dump(OUT/'audit.json',out);print(out)
if __name__=='__main__':main()
