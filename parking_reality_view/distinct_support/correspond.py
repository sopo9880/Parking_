"""A read-only test of whether witness masks can distinguish their two anchors."""
from dataclasses import dataclass
from pathlib import Path
from itertools import product
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'proposal_diagnosis'))
import supply as io
from supply import np, cv
from rules import g, support, with_self

MODELS = ('SE', 'X', 'H')
TIME = dict(before=(-1,-2,-3,-4), after=(1,2,3,4),
            distant_before=(-120,-121,-122,-123), distant_after=(120,121,122,123))


def patches(pack, hw):
    return [g.blob(it, hw) for it in pack['m']]


def put(p, overlap, op):
    l,t = max(p.x,overlap.x), max(p.y,overlap.y)
    r,b = min(p.r,overlap.r), min(p.b,overlap.b)
    if l<r and t<b:
        op(p.cut(l,t,r,b), overlap.cut(l,t,r,b), out=p.cut(l,t,r,b))


def exclusive(p,q):
    # Explicit zero exterior avoids treating a cropped edge as a filled 3x3 neighborhood.
    if not p.area:
        return p
    e=g.Patch(p.x,p.y,np.ascontiguousarray(p.p>0,dtype=np.uint8))
    put(e,q,lambda x,y,out: np.multiply(x, y==0, out=out))
    return g.Patch(p.x,p.y,cv.erode(e.p,np.ones((3,3),np.uint8),
                                    borderType=cv.BORDER_CONSTANT,borderValue=0))


def combined(a,b):
    if not min(a.area,b.area):
        return a if a.area else b
    x,y=min(a.x,b.x),min(a.y,b.y)
    buf=np.zeros((max(a.b,b.b)-y,max(a.r,b.r)-x),np.uint8)
    p=g.Patch(x,y,buf)
    for part in (a,b):
        put(p,part,np.bitwise_or)
    return g.Patch(x,y,buf)


@dataclass
class Witness:
    masks: list
    mutual: np.ndarray

    @classmethod
    def make(cls, seq):
        return cls(seq,with_self(seq))


class Pair:
    def __init__(self,a,b):
        self.masks=[a,b]
        self.core=[exclusive(a,b),exclusive(b,a)]
        self.areas=np.array([v.area for v in self.core],np.int64)

    def judge(self, witness):
        """One witness head at one time. No pairing across heads or times."""
        vals=g.overlaps(self.masks,witness.masks)
        sim=witness.mutual
        state=support(vals,sim,0,1)[0]
        clone=any(support(vals,sim,k,k)[0]==2 for k in [0,1])
        report=dict(single=state==1,dual=state==2,clone=clone,prefer=False,distinct=False)
        if state!=2:
            return report
        choices=[]
        for a,b in ((0,1),(1,0)):
            choices.append(np.flatnonzero((vals[a]>=.25)&(vals[a]>vals[b])))
        for i,j in product(*choices):
            if i==j or sim[i,j]>.10:
                continue
            report['prefer']=True
            if not self.areas.all():
                break
            hits=g.intersections(self.core,[witness.masks[i],witness.masks[j]])
            if (4*hits.diagonal()>=self.areas).all() and (10*hits[[0,1],[1,0]]<=self.areas).all():
                report['distinct']=True
                break
        return report


def pooled(entries):
    items=list(entries)
    return {k:any(v[k] for v in items) for k in items[0]}


def slide(rows):
    """A short edge must occur twice in a row in the same model."""
    assert len(rows)==4 and all(set(v)==set(rows[0]) for v in rows)
    return {k:any(rows[n][head][k] and rows[n+1][head][k] for head in rows[0] for n in range(3))
            for k in next(iter(rows[0].values()))}


def match_one(mask,witness):
    return bool(np.any(g.overlaps([mask],witness.masks)>=.50))


def proposals(p,d,x,hw):
    """Extract only candidate indices, without the answer region/vehicle labels."""
    seq=p['SN']['b']
    b=np.array(seq,dtype=float).reshape(-1,6)[:,:4]
    a=np.array(p['SE']['b'],dtype=float).reshape(-1,6)[:,:4]
    old=list(g.match(g.bb(a,b),.5).values())
    rest=sorted(set(range(len(b)))-set(old))
    iou=g.bb(b[rest],b[old])
    cov=g.bb(b[rest],b[old],True)
    hot={(i,j):why for i,j,_,ok,why,_ in d['pairs'] if ok}
    special=set()
    for q,i in enumerate(rest):
        eligible=np.flatnonzero(cov[q]>=.75)
        if len(eligible):
            best=max(eligible,key=lambda v:iou[q,v])
            j=old[best]
            e=tuple(sorted((i,j)))
            if iou[q,best]<=.60 and e in hot and seq[i][5]==seq[j][5]:
                special.add(e)
    suppressed={(i,j)for i,j,_,_,drop in x['result']['representatives'] if drop is not None}
    for i,j,codes,ok,why,drop in d['pairs']:
        key=(i,j)
        yield (i,j),dict(family='A',hot=bool(ok),old=key in special,
                         acted_v=drop is not None,acted_r=key in suppressed,
                         flags=codes)
    for i,j,v,_,_ in x['result']['extra']:
        if j is not None and v>=.50:
            yield (i,j),dict(family='B',hot=True,old=False,
                             acted_v=False,acted_r=False,flags=None)


def additions(d):
    return sorted(set(d['idx']['S'])-set(d['idx']['V']))
