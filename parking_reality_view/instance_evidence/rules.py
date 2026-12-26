"""Blind per-image policy. No camera index, clock, label, count prior or location prior as arguments."""
from dataclasses import dataclass
from time import perf_counter_ns as ns
import numpy as np
import geometry as g

ARMS=('SE','A','X','H','M','V','B','U','S')
FUSED=('A','M','V','B','U','S')


@dataclass
class Set:
    b: np.ndarray
    p: list

    @classmethod
    def load(cls,pack,hw):
        b=np.array(pack['b'],float).reshape(-1,6)
        p=[g.blob(it,hw) for it in pack['m']]
        assert len(b)==len(p)
        return cls(b,p)

    @property
    def xy(self):
        return self.b[:,:4]

    def by_score(self):
        return np.argsort(-self.b[:,4],kind='stable').tolist()


def with_self(patches):
    """Symmetric pairwise overlaps, with zero diagonal."""
    a=g.overlaps(patches,patches)
    np.fill_diagonal(a,0.)
    return a


def support(scores,mutual,i,j):
    """Return 2 for two disjoint witnesses, 1 for one shared witness, otherwise 0."""
    a,b=(np.flatnonzero(scores[k]>=.25) for k in (i,j))
    if len(a)==len(b)==1 and a[0]==b[0]:
        return 1,int(a[0])
    if len(a) and len(b):
        for x in a:
            for y in b:
                if x!=y and mutual[x,y]<=.10:
                    return 2,None
    return 0,None


def arbitration(sn,witnesses):
    sim=with_self(sn.p)
    hot=sim>.60
    degree=hot.sum(1)
    m=[]
    for i in sn.by_score():
        if not any(hot[i,j] for j in m):
            m.append(i)
    m.sort()
    cover=g.bb(sn.xy,sn.xy,True)
    pairs=np.argwhere(np.triu((cover>=.75)|hot,1))
    removed=set()
    led=[]
    if len(pairs):
        sources=[(g.overlaps(sn.p,q.p),with_self(q.p)) for q in witnesses]
        for i,j in pairs.tolist():
            score=sn.b[[i,j],4]
            s=np.zeros(2)
            codes=[]
            for table,among in sources:
                k,column=support(table,among,i,j)
                codes.append(k)
                if k==1:
                    s+=table[[i,j],column]
            conflict=bool(hot[i,j])
            if 2 in codes:
                why='two'
            elif not conflict:
                why='box_only'
            elif degree[i]!=1 or degree[j]!=1:
                why='multiple'
            elif codes[1:]==[1,1]:
                why='representative'
            else:
                why='unknown'
            omit=None
            if why=='representative':
                omit=j if (s[0],score[0])>=(s[1],score[1]) else i
                assert omit not in removed
                removed.add(omit)
            led.append([i,j,codes,conflict,why,omit])
    v=[i for i in range(len(sn.p)) if i not in removed]
    return m,v,led


def separated(p,q):
    """Check min-area containment against each neighbor, then the union of covered pixels."""
    if p.area==0:
        return False
    covered=None
    for a in q:
        x,y=max(p.x,a.x),max(p.y,a.y)
        r,b=min(p.r,a.r),min(p.b,a.b)
        if a.area==0 or x>=r or y>=b:
            continue
        common=a.cut(x,y,r,b)&p.cut(x,y,r,b)
        inter=int(np.count_nonzero(common))
        if 4*inter>=min(a.area,p.area):
            return False
        if inter:
            if covered is None:
                covered=np.zeros_like(p.p)
            covered[y-p.y:b-p.y,x-p.x:r-p.x]|=common
    return covered is None or 4*np.count_nonzero(covered)<p.area


def proposals(sn,h,v,hw):
    k=len(sn.p)
    segs=sn.p+h.p
    b=np.vstack((sn.xy,h.xy))
    cover=g.bb(h.xy,sn.xy[v],True)
    pair=g.bb(h.xy,b)
    scale=960/max(hw)
    out={key:list(v) for key in 'BUS'}
    why=[]
    for i in h.by_score():
        x,y,r,bottom=h.xy[i]
        box=h.p[i]
        ix=k+i
        typ=(int(box.area*scale**2<32**2 and box.area>0)
             +2*int(min(x,y,hw[1]-r,hw[0]-bottom)*scale<=2)
             +4*int(np.any(cover[i]>=.10)))
        if np.all(pair[i,out['B']]<.50):
            out['B'].append(ix)
        for a in 'US':
            if a=='S' and not typ:
                continue
            if separated(box,[segs[z] for z in out[a]]):
                out[a].append(ix)
        why.append([ix,typ])
    return out,why


def decide(packs,hw):
    t0=ns()
    sn,se,x,h=(Set.load(packs[q],hw) for q in ('SN','SE','X','H'))
    t1=ns()
    m,v,pairs=arbitration(sn,(se,x,h))
    t2=ns()
    extra,cues=proposals(sn,h,v,hw)
    result=dict(idx=dict(A=list(range(len(sn.p))),M=m,V=v,**extra),pairs=pairs,cues=cues)
    t3=ns()
    result['ms']=[(t1-t0)/1e6,(t2-t1)/1e6,(t3-t2)/1e6]
    return result


def per_image(row):
    return [{a:pack[j] for a,pack in row['models'].items()} for j in range(len(row['models']['SN']))]


def variants(packs,idx):
    """Preserve original indices across censoring and additions for paired scoring."""
    h=packs['H']
    sn=packs['SN']
    all_b=sn['b']+h['b']
    all_m=sn['m']+h['m']
    out={a:packs[a] for a in ('SE','X','H')}
    for a,q in idx.items():
        out[a]=dict(b=[all_b[j] for j in q],m=[all_m[j] for j in q])
    return out
