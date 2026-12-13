"""Post hoc counts-only audit. Do not import this module for inference."""
import argparse
from collections import Counter
import csv
from pathlib import Path

from diagnostics import assessment, collisions, measures, change_report, field_transitions, hist
from frozen import OUT, LOCAL, MANIFEST, NAMES, checked, read, save, sha, HERE

LABEL_HASH='3f9a9be4798dfeb4c6766f0b357bdb1d2a9d3e47d9db643a1a3443888241cab9'


def source(csv_path,times):
    if sha(csv_path)!=LABEL_HASH:raise ValueError('Use the archived 124-row evaluation only')
    with csv_path.open(encoding='utf-8-sig',newline='') as f:
        raw=list(csv.DictReader(f))
    ticks=[60*int(m)+int(s) for row in raw for m,s in [row['timestamp'].split(':')]]
    if times!=ticks:raise ValueError('Reference grid')
    columns={**{c:'cctv'+str(i)+'_count' for i,c in enumerate(NAMES,1)},
             'unique':'ground_truth_unique_vehicle_count','occupied':'ground_truth_occupied_space_count'}
    data={c:[int(r[field]) for r in raw] for c,field in columns.items()}
    prior=read(LOCAL/'ParkingMovingCount'/'temporal-field'/'scored-local-series.json')
    if prior['times']!=ticks or prior['historical']!=data:raise ValueError('Archived label transcription mismatch')
    pairs={r['overlap_cctv'] for r in raw}
    return list(zip(*(data[x] for x in NAMES))),data['unique'],data['occupied'],len(pairs)


def compare(t,d,u,o):
    sums=list(map(sum,t))
    det=list(map(sum,d))
    deltas=[m-n for m,n in zip(sums,u)]
    stats=dict()
    for j,c in enumerate(NAMES):
        given=[x[j] for x in t]
        observed=[x[j] for x in d]
        stats[c]=dict(all=measures(observed,given),after_initial=measures(observed[1:],given[1:]),
                      deltas=change_report(observed,given))
    stats['sum_against_panel_sum']=dict(all=measures(det,sums),after_initial=measures(det[1:],sums[1:]),
                                       deltas=change_report(det,sums))
    stats['sum_scope_difference']=dict(all=measures(det,u),after_initial=measures(det[1:],u[1:]))
    stats['exact_vector']=sum(a==b for a,b in zip(t,d))
    stats['same_sum_wrong_vector']=sum(sum(a)==sum(b) and a!=b for a,b in zip(t,d))
    stats['detector_errors_cancelled']=sum(any(x>y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))
                                           for a,b in zip(t,d))
    values=dict(human_panels=t,detector_panels=d,human_sum=sums,detector_sum=det)
    ambiguity={k:dict(unique=collisions(y,u),occupied=collisions(y,o)) for k,y in values.items()}
    cases,changes=field_transitions(t,u,o,d)
    for v in cases:
        assert v['least_changed'] is not None
    return dict(panel=stats,excess=hist(deltas),unique_minus_occupied=hist(a-b for a,b in zip(u,o)),
                human=assessment(t,u),observed=assessment(d,u),collisions=ambiguity,changes=changes),cases


def run(path):
    cache=checked()
    t,u,o,tags=source(path,cache['ticks'])
    d=list(map(tuple,cache['inputs']))
    output,cases=compare(t,d,u,o)
    save(OUT/'transitions-private.json',cases)
    results=dict(sha_counts=read(OUT/MANIFEST)['counts'],sha_reference=LABEL_HASH,
         second_transcription=True,overlap_tag_distinct=tags,sample_count=len(u),
         no_fit=True,vehicle_ids=None,physical_scope=None,**output)
    save(OUT/'history.json',results)
    print('histogram of excess',results['excess'],'distinct tags',tags)
    for name in ['human','observed']:
        v=results[name]
        print(name,v['consistent'],v['full'],v['tree'],v['tree_positive_feasible'],v['ambiguity_after_three_exact_pair_counts'])
    print(results['changes'])
    for k,v in results['collisions'].items():print(k,v['unique'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--history',type=Path,default=HERE.parents[1]/'sample_ground_truth.csv')
    if not __debug__:raise RuntimeError('Enable assertions')
    run(p.parse_args().history)
