"""Which unobserved local places have direct support in the OTHER two cameras?

Only cached observations, a fixed candidate graph, and capture minutes are required.
No reprojection of boxes or claim of a vehicle identity. No modification to the raw count.
"""
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from base import OUT, dump, read, sha
from three_trial import PREDICTED

LOCATIONS='assistance-local.json'


def evidence(target, active, edges):
    """Independent of any current detector output from the target camera."""
    present={tuple(p) for p in active if p[0]!=target}
    result=defaultdict(list)
    for a,b in edges:
        if a[0]==b[0]:
            raise ValueError('Within-camera edge')
        if b[0]==target:
            a,b=b,a
        if a[0]==target and tuple(b) in present:
            result[a[1]].append(tuple(b))
    return [[key,sorted(v)] for key,v in sorted(result.items())]


def run():
    start=perf_counter()
    stamp=read('three-seal.json')
    if sha(OUT/PREDICTED)!=stamp['sealed']:
        raise ValueError('Cannot use unsealed observations')
    data=read(PREDICTED)
    rows=[];supplement=0
    for r in data['table']:
        key='-'.join(map(str,r['cameras']))
        model=data['models'][key]
        assert model['views']==r['cameras'] and r['day']>max(model['days'])
        edges=model['retained']
        for target in r['cameras']:
            active=r['active']
            direct=sorted(i for c,i in active if c==target)
            extra=evidence(target,active,edges)
            masked=evidence(target,[(v,i) for v,i in active if v!=target],edges)
            if extra!=masked:raise ValueError('Target leakage')
            supplement+=len({i for i,s in extra}-set(direct))
            rows.append(dict(cameras=r['cameras'],day=r['day'],minutes=r['minutes'],
                             target=target,direct=direct,remote=extra))
    dump(LOCATIONS,rows)
    dump('assist-seal.json',dict(source=stamp['sealed'],output=sha(OUT/LOCATIONS),
         code=sha(Path(__file__)),masked_checks=len(rows),supplement=supplement,
         seconds=perf_counter()-start))
    print('sealed',len(rows),'targets, additions',supplement)


if __name__=='__main__':run()
