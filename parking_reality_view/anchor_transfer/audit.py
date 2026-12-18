"""Independent exhaustive simplex point location, scalar spacing/gates, and annotation assignment."""
import json,sys
from collections import Counter
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.spatial import Delaunay
from scipy.optimize import linear_sum_assignment
from paths import CACHE,REPORT,models,dump,sha
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'clock_geometry'))
from parking_refs import load

def mapped(x,y,tri,z,mode):
    if mode=='T':return z+np.median(y-x,axis=0)
    if mode=='A':
        h=np.column_stack((x,np.ones(len(x))))
        return np.r_[z,1.]@np.linalg.pinv(h)@y
    for s in tri:
        w=np.linalg.solve(np.vstack((x[s].T,np.ones(3))),np.r_[z,1.])
        if min(w)>=-1.e-9:return w@y[s]
    return None

def directional(x,y,xi,yi,mode):
    xx,yy=x[xi],y[yi]
    avail=[k for k in range(len(y)) if k not in yi];pairs=set()
    if not avail:return pairs
    tri=Delaunay(xx).simplices if mode=='L' else []
    for i,z in enumerate(x):
        if i in xi:continue
        q=mapped(xx,yy,tri,z,mode)
        if q is None:continue
        v=sorted((float(np.linalg.norm(q-y[k])),k) for k in avail)
        d,j=v[0]
        spacing=min(np.linalg.norm(y[j]-w) for k,w in enumerate(y) if k!=j)
        if (len(v)==1 or v[1][0]-d>1.e-10) and spacing>1.e-10 and d<=.4*spacing+1.e-10:pairs.add((i,j))
    return pairs

def independently(x,y,seed,mode):
    if len(seed)<3:return set()
    u,v=np.array(seed).T
    if min(np.linalg.matrix_rank(x[u]-x[u[0]]),np.linalg.matrix_rank(y[v]-y[v[0]]))<2:return set()
    if mode=='N':v=np.r_[v[1:],v[0]];mode='L'
    return directional(x,y,u,v,mode)&{(j,i) for i,j in directional(y,x,v,u,mode)}

def refs(cent,boxes):
    idx=list(boxes); costs=np.zeros((len(cent),len(idx)));count=min(costs.shape)+1
    for i,(x,y) in enumerate(cent):
        for j,k in enumerate(idx):
            a,b,w,h=boxes[k];ux,uy=(x-a)/w,(y-b)/h
            if 0<=ux<=1 and 0<=uy<=1:costs[i,j]=count-np.hypot(ux-.5,uy-.5)
    ii,jj=linear_sum_assignment(costs,maximize=True)
    full={};strict=set()
    for i,j in zip(ii,jj):
        if costs[i,j]>0:
            full[i]=idx[j]
            if sum(costs[i]>0)==1 and sum(costs[:,j]>0)==1:strict.add(i)
    return full,strict

def main():
    allm=models();frozen=CACHE/'frozen.json';r=json.loads((REPORT/'results.json').read_bytes())
    assert sha(frozen)==r['frozen_sha256']
    fs=json.loads(frozen.read_bytes());box,_=load();cache={};ct=Counter(); overlap=Counter()
    for ent,agg in zip(fs,r['by_pair']):
        a,b,c=ent['a'],ent['b'],ent['c'];m=allm['-'.join(map(str,sorted((a,b,c))))];xy=[]
        for k in (a,b):
            bb=np.asarray(m['locations'][str(k)]);pos=(bb[:,:2]+bb[:,2:])*.5;xy.append(pos)
            if k not in cache:cache[k]=refs(pos,box[k])
        x,y=xy;hold=list(map(tuple,ent['hold']));seeds=sorted((i,j) for (s,i),(t,j) in m['retained'] if (a,b)==(s,t))
        assert set(hold)==set(seeds[2::3])
        iset,jset=({s[0] for s in seeds},{s[1] for s in seeds})
        (ra,sa),(rb,sb)=cache[a],cache[b];avail=sum(1 for i,s in ra.items() for j,t in rb.items() if i not in iset and j not in jset and s==t);assert avail==agg['eligible_common']
        sets={}
        for phase,trained,modes in [('novel',seeds,'TALN'),('check',[s for s in seeds if s not in hold],'TAL')]:
            for mode in modes:
                pred=independently(x,y,trained,mode);assert pred==set(map(tuple,ent[phase][mode])),(a,b,phase,mode)
                ct['prediction_sets']+=1;ct['predictions']+=len(pred)
                if phase=='novel':
                    same={(i,j) for i,j in pred if i in ra and j in rb and ra[i]==rb[j]}
                    wrong={(i,j) for i,j in pred if i in ra and j in rb and ra[i]!=rb[j]}
                    unk=pred-same-wrong;g=agg['methods'][mode]
                    for k,n in [('same',len(same)),('wrong',len(wrong)),('unknown',len(unk)),('strict_same',sum(i in sa and j in sb for i,j in same)),('strict_wrong',sum(i in sa and j in sb for i,j in wrong))]:
                        assert n==g.get(k,0),(a,b,mode,k)
                    sets[mode]=same
                else:assert len(pred&set(hold))==agg['methods'][mode]['held_recovered']
        overlap['local_correct_also_affine']+=len(sets['L'] & sets['A'])
        overlap['local_correct_not_affine']+=len(sets['L']-sets['A'])
        overlap['affine_correct_not_local']+=len(sets['A']-sets['L'])
    audit=dict(**ct,**overlap,primary_pairs=len(fs),label_assignments_rebuilt=len(cache),mismatches=0)
    dump(REPORT/'audit.json',audit);print(audit)
if __name__=='__main__':main()
