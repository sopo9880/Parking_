"""Post-evaluation bounds only. No best path, per-frame choices or corrected series are output."""
from collections import Counter
import csv
from itertools import pairwise, product
from math import sqrt
from record import digest, read, write, program, LAB, PROJECT

LABEL_HASH = '3f9a9be4798dfeb4c6766f0b357bdb1d2a9d3e47d9db643a1a3443888241cab9'
POLICIES = ('subsets','with_reduced')
FIELDS = ('top_left','bottom_left','bottom_right','sum')


def families(rows):
    """Enumerate available counts at each screen before opening any reference data."""
    frames = sorted((r['tick'],r) for r in rows if r['tick'] is not None and r['tick']>=3000)
    if [t for t,_ in frames]!=list(range(3000,12301,100)):
        raise ValueError('Need the full held grid')
    alternatives={m:[] for m in POLICIES}
    for _,r in frames:
        choices={m:[] for m in POLICIES}
        for cam in ('1','2','3'):
            n=len(r['main'][cam])
            local=r['local'][cam]
            extras=local['more']
            if len({p for p,j in extras})!=len(extras) or len({j for p,j in extras})!=len(extras):
                raise ValueError('Proposals compete')
            if {p for p,j in local['direct']} & {p for p,j in extras}:
                raise ValueError('Position already taken')
            opts=frozenset(range(n,n+len(extras)+1))
            choices['subsets'].append(opts)
            choices['with_reduced'].append(opts|{len(r['auxiliary'][cam])})
        for m,v in choices.items():
            alternatives[m].append(tuple(v)+(frozenset(sum(x) for x in product(*v)),))
    return alternatives


def reference(file):
    if digest(file)!=LABEL_HASH:
        raise ValueError('Unexpected evaluation file')
    with file.open(encoding='utf-8-sig',newline='') as f:
        records=list(csv.DictReader(f))
    times=[60*int(m)+int(s) for r in records for m,s in [r['timestamp'].split(':')]]
    if times!=list(range(0,1231,10)):
        raise ValueError('Reference grid')
    panels=[tuple(int(r[f'cctv{i}_count']) for i in (1,2,3)) for r in records[30:]]
    return [v+(sum(v),) for v in panels]


def measures(choices,y):
    if not y or len(y)!=len(choices) or not all(choices):
        raise ValueError('Incomplete or unaligned data')
    errors=[min(abs(x-t) for x in z) for z,t in zip(choices,y,strict=True)]
    low=sum(max(z)<t for z,t in zip(choices,y))
    high=sum(min(z)>t for z,t in zip(choices,y))
    a=sum(errors)
    b=sum(e*e for e in errors)
    return dict(n=len(y),absolute_floor=a,squared_floor=b,mae_floor=a/len(y),
                rmse_floor=sqrt(b/len(y)),exact_ceiling=errors.count(0),always_low=low,
                always_high=high,gap=len(y)-errors.count(0)-low-high)


def transitions(choices,y):
    """Max-plus DP on feasible count sets. Each bound is a separate objective."""
    if not y or len(y)!=len(choices) or not all(choices):
        raise ValueError('Incomplete or unaligned data')
    objective = ('all_amount','changed_amount','changed_direction','unchanged_correct')
    best = {x:(0,)*len(objective) for x in choices[0]}
    separate=Counter()
    for nxt,(left,right) in zip(choices[1:],pairwise(y),strict=True):
        target=right-left
        separate['changed' if target else 'unchanged']+=1
        gains={}
        for x in nxt:
            for p in best:
                d=x-p
                gains[x,p]=(int(d==target),int(target!=0 and d==target),
                            int(d*target>0),int(target==0 and d==0))
        new={}
        for x in nxt:
            new[x]=tuple(max(prev[i]+gains[x,p][i] for p,prev in best.items())
                         for i in range(len(objective)))
        for i,key in enumerate(objective):
            separate[key]+=max(s[i] for s in gains.values())
        best=new
    joint={key:max(v[i] for v in best.values()) for i,key in enumerate(objective)}
    assert all(joint[k]<=separate[k] for k in objective)
    return dict(changed=separate.pop('changed',0),unchanged=separate.pop('unchanged',0),
                separate_ceiling=dict(separate),compatible_ceiling=joint,
                spurious_minimum=sum(a==b for a,b in pairwise(y))-joint['unchanged_correct'])


def limits(choices,truth):
    if len(choices)!=len(truth) or any(len(row)!=4 for row in [*choices,*truth]):
        raise ValueError('Need synchronized triples and sums')
    summary={}
    for i,name in enumerate(FIELDS):
        z=[c[i] for c in choices]
        y=[a[i] for a in truth]
        summary[name]=dict(**measures(z,y),changes=transitions(z,y))
    summary['pooled']=measures([g for row in choices for g in row[:3]],
                               [g for row in truth for g in row[:3]])
    failures=Counter(sum(t not in z for z,t in zip(row[:3],v[:3]))
                     for row,v in zip(choices,truth))
    triple=failures[0]
    assert triple<=summary['sum']['exact_ceiling']
    return dict(summary,simultaneous_ceiling=triple,unavoidable_by_panel=[failures[i] for i in range(4)],
                sum_attainable_without_joint=summary['sum']['exact_ceiling']-triple)


def run():
    stamp=read(LAB/'panels-seal.json')
    if digest(LAB/'panels-private.json')!=stamp['sealed']:
        raise ValueError('Unverified inputs')
    choices=families(read(LAB/'panels-private.json')['rows'])
    truth=reference(PROJECT.parent/'sample_ground_truth.csv')
    result={k:limits(s,truth) for k,s in choices.items()}
    for k,r in result.items():
        print(k,'joint ceiling',r['simultaneous_ceiling'],'failures',r['unavoidable_by_panel'])
        print('sum',r['sum'])
        print('pooled',r['pooled'])
    out=dict(post_evaluation_only=True,corrected_output=False,code=program('limits.py','LIMITS_ko.md'),
             parent=stamp['sealed'],reference_sha=LABEL_HASH,feasibility=result)
    write(LAB/'limits.json',out)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
