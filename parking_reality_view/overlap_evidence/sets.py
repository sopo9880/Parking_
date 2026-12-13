"""Integer set identities, without fitting, identifiers, clocks or predictions.

Views are A, B, C. The order of pair counts is AB, AC, BC. Inclusive
pair counts include t. All functions operate on ONE snapshot only.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from typing import NamedTuple


class Pattern(NamedTuple):
    a_only: int
    b_only: int
    c_only: int
    ab_only: int
    ac_only: int
    bc_only: int
    abc: int

    @property
    def panels(self):
        a,b,c,x,y,z,t=self
        return (a+x+y+t,b+x+z+t,c+y+z+t)

    @property
    def inclusive(self):
        return (self.ab_only+self.abc,self.ac_only+self.abc,self.bc_only+self.abc)

    @property
    def shared_objects(self):
        return sum(self[3:])

    @property
    def excess(self):
        return self.shared_objects+self.abc


def validate(margins):
    if len(margins)!=3 or any(type(n) is not int or n<0 for n in margins):
        raise ValueError('need three non-negative integer counts')


def bounds(panels, intersections=None):
    """Sharp possible union sizes. No observations outside the three sets."""
    validate(panels)
    if intersections is None:return max(panels),sum(panels)
    validate(intersections)
    a,b,c=panels
    u,v,w=intersections
    low=max(0,u+v-a,u+w-b,v+w-c)
    high=min(u,v,w)
    if high<low:raise ValueError('incompatible intersections')
    base=sum(panels)-sum(intersections)
    return base+low,base+high


def pivot_limits(panels,anchor,first,second):
    """If a single view's two pair intersections were known, not the third."""
    validate(panels)
    if anchor not in range(3):raise ValueError('unknown pivot')
    others=[n for k,n in enumerate(panels) if k!=anchor]
    x,y=others
    if not (0<=first<=min(panels[anchor],x) and 0<=second<=min(panels[anchor],y)):
        raise ValueError('inconsistent pivot')
    ma=sum(panels)-first-second
    return ma-min(x-first,y-second),ma


@lru_cache(maxsize=256)
def enumerate_profiles(panels,union):
    """Enumerate all feasible cardinalities, not all permutations of individual cars."""
    lo,hi=bounds(panels)
    if type(union) is not int or union<0:raise ValueError('union count')
    if not lo<=union<=hi:return ()
    a,b,c=panels
    excess=hi-union
    out=[]
    for t in range(min(a,b,c,excess//2)+1):
        xsum=excess-2*t
        # The pair opposite a camera must cover the part that would exceed its size.
        mx=max(0,xsum+t-c)
        my=max(0,xsum+t-b)
        mz=max(0,xsum+t-a)
        for x in range(mx,xsum-my-mz+1):
            for y in range(my,xsum-x-mz+1):
                z=xsum-x-y
                r=Pattern(a-x-y-t,b-x-z-t,c-y-z-t,x,y,z,t)
                assert min(r)>=0 and sum(r)==union and r.panels==panels
                out.append(r)
    return tuple(out)


def span(seq):
    return min(seq),max(seq)


@lru_cache(maxsize=256)
def profile_report(panels,union):
    rows=enumerate_profiles(panels,union)
    if not rows:return dict(feasible=False,patterns=0)
    intersections=[r.inclusive for r in rows]
    chain=[r for r in rows if not r.ac_only and not r.abc]
    keys=('ab','ac','bc')
    by_pair={name:span([p[i] for p in intersections]) for i,name in enumerate(keys)}
    widths=[b-a for a,b in (bounds(panels,p) for p in intersections)]
    ambiguities={}
    for size in (1,2,3):
        for sub in combinations(range(3),size):
            groups=Counter(tuple(p[i] for i in sub) for p in intersections)
            ambiguities['_'.join(keys[j] for j in sub)]=max(groups.values())
    return dict(feasible=True,patterns=len(rows),pair_ranges=by_pair,
        three=span([p.abc for p in rows]),multi=span([p.shared_objects for p in rows]),
        sole=span([sum(p[:3]) for p in rows]),
        tree_patterns=len(chain),tree_positive=sum(r.ab_only>0 and r.bc_only>0 for r in chain),
        union_width_if_all_pairs_known=span(widths),worst_remaining_given_union_and_pairs=ambiguities)


def union_ids(groups):
    """Oracle for evaluating a public three-view annotated snapshot ONLY."""
    a,b,c=map(set,groups)
    triple=len(a&b&c)
    return Pattern(len(a-b-c),len(b-a-c),len(c-a-b),len(a&b)-triple,len(a&c)-triple,
                   len(b&c)-triple,triple)


def possible_one_change(pre,post,du):
    """Existence of an instantaneous single membership change, ignoring identities.

    A simultaneous exit and independent entry is not a single change. For du=0,
    some assignments require more than a single membership change; use complete
    pattern matching for exact feasibility rather than this sign test alone.
    """
    if abs(du)>1:return False
    if du<0:return possible_one_change(post,pre,-du)
    if du>0:return all(y-x in (0,1) for x,y in zip(pre,post)) and pre!=post
    return all(abs(y-x)<=1 for x,y in zip(pre,post))


def min_edit(first,second):
    """Minimum individual membership changes between two admissible count patterns.

    Leave min(x_i,y_i) entries alone, then replace from the surplus to the
    deficit and use outside entries/exits for the remaining imbalance.
    """
    return max(sum(first),sum(second))-sum(map(min,first,second))
