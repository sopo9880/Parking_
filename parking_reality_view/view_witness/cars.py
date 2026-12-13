"""Post-seal car annotation checks. Location labels and vehicle boxes are distinct."""
from collections import Counter
from pathlib import Path
from record import METRICS, read
from witness import xy
import numpy as np
from parking_refs import match
from instance_audit import allowed, annotated, box_iou, one_to_one


def instances(directory):
    hashes = read(METRICS/'instance.json')['hashes']
    refs = {}
    for cam in range(1,10):
        photos,h = annotated(Path(directory),cam)
        if h!=hashes[str(cam)]:
            raise ValueError('Car annotation archive changed')
        refs.update(photos)
    return refs


def pairs(s):
    u,v=one_to_one((s>=.5)*(min(s.shape)+1+s))
    return dict(zip(u.tolist(),v.tolist(),strict=True))


def fraction(n, d):
    return n/d if d else None


def counts(c):
    n=c['rated']
    return dict(c, precision=fraction(c['tp'],c['submitted']),recall=fraction(c['tp'],c['truth']),
        new_precision=fraction(c['found'],c['admitted']),mae=fraction(c['abs'],n),
        rmse=(c['sq']/n)**.5 if n else None, fp=c['submitted']-c['tp'],fn=c['truth']-c['tp'])


class CarCheck:
    """Remove disallowed boxes at scoring, not at selection."""
    def __init__(self, ref, boxes, alternate, patches):
        self.available=ref is not None
        self._cache={}
        self.patch={}
        self.source={}
        if not self.available:
            return
        area, pooled = ref
        labels=pooled[allowed(pooled,area,'center')]
        aa,bb=xy(boxes),xy(alternate)
        original=np.flatnonzero(allowed(aa,area,'center'))
        self.allowed=set(np.flatnonzero(allowed(bb,area,'center')).tolist())
        self.n=len(labels)
        self.main=len(original)
        s=box_iou(aa[original,None],labels[None])
        hits=pairs(s)
        self.source={int(original[k]):v for k,v in hits.items()}
        self.taken=set(hits.values())
        self.free=np.array(sorted(set(range(self.n))-self.taken),dtype=int)
        self.s=box_iou(bb[:,None],labels[None])
        by,strict,_=match(labels,patches)
        self.patch={p:(i,strict.get(i)==p) for i,p in by.items()}

    def support(self,slot):
        if not self.available:
            return 'no_file'
        if slot not in self.patch:
            return 'no_center'
        lab,single=self.patch[slot]
        return ('unique_' if single else 'contested_')+('hit' if lab in self.taken else 'miss')

    def assess(self, selected):
        key=tuple(sorted(selected))
        if len(set(key))!=len(key):
            raise ValueError('Duplicated proposal')
        if key not in self._cache:
            self._cache[key]=self._evaluate(key)
        return self._cache[key]

    def _evaluate(self,key):
        if not self.available:
            return Counter(all_photos=1,requested=len(key),no_annotation=1,
                           proposal_missing_file=len(key)),{j:'no_annotation' for j in key}
        allowed=np.array([j for j in key if j in self.allowed],int)
        m=self.s[allowed]
        extra=pairs(m[:,self.free])
        u=len(extra)
        flags={j:'outside' for j in key}
        for i,j in enumerate(allowed.tolist()):
            if i in extra:
                flags[j]='found'
            elif (m[i,self.free]>=.5).any():
                flags[j]='competing'
            elif (m[i]>=.5).any():
                flags[j]='already_matched'
            else:
                flags[j]='no_match'
        n=self.main+len(allowed)
        hit=len(self.taken)+u
        e=n-self.n
        c=Counter(flags.values())
        c.update(all_photos=1,rated=1,truth=self.n,requested=len(key),submitted=n,
                tp=hit,admitted=len(allowed),abs=abs(e),sq=e*e,signed=e,exact=int(e==0),
                complete=int(e==0 and hit==n),improved=int(abs(e)<abs(self.main-self.n)),
                worse=int(abs(e)>abs(self.main-self.n)))
        assert c['found']==u and c['admitted']==u+c['competing']+c['already_matched']+c['no_match']
        return c,flags
