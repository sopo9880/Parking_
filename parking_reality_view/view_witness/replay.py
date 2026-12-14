"""Check the public three-view call using retained detector data. No location or count labels."""
from time import perf_counter_ns
import numpy as np
import psutil

from record import LAB, program, write, read, digest
from predict import load_locked, lookup, GRAPHS, DIRECTIONS
from witness import POLICIES, observe_three


def groups(points, graph):
    """Count disjoint cliques by their canonical representative (check only)."""
    return len({min(graph.get(p,set())|{p}) for p in points})


def verify(timing, data, edges, clocks, training, main, extra, graph, expected, additions):
    begin=perf_counter_ns()
    x=observe_three(data,edges,main,extra,clocks,training)
    timing.append((perf_counter_ns()-begin)*1.e-6)
    assert x['latest_minute']==max(clocks.values())
    assert x['frames']==expected
    assert all(x[k] is None for k in ('identity','unique_cars','facility_total'))
    active={(cam,i) for cam,row in expected.items() for i,j in row['direct']}
    for policy in POLICIES:
        choice={tuple(y) for y in additions[policy]}
        assert sorted(choice)==x['supplemental'][policy]
        assert x['group_counts'][policy]==groups(active|choice,graph)


def duration(times):
    return dict(groups=len(times),screen_assignments=3*len(times),policy_checks=len(times)*len(POLICIES),
                call_ms=np.percentile(times,[50,95,99]),total_seconds=sum(times)/1000)


def field():
    seal=read(LAB/'panels-seal.json')
    assert digest(LAB/'panels-private.json')==seal['sealed']
    rows=read(LAB/'panels-private.json')
    positions=rows['positions']
    # Empty connections imply zero cross-view budget for all frequencies.
    freq={c:[0]*len(pos) for c,pos in positions.items()}
    times=[]
    tally=0
    prev=None
    for r in rows['rows']:
        if r['tick'] is None or r['tick']<3000:
            continue
        if prev is not None:assert prev+100==r['tick']
        prev=r['tick']
        clocks=dict.fromkeys(positions,r['tick']//600)
        proposed={q:[] for q in POLICIES}
        proposed['B']=[(c,i) for c,v in r['local'].items() for i,_ in v['more']]
        tally += len(proposed['B'])
        verify(times,positions,[],clocks,freq,r['main'],r['auxiliary'],{},r['local'],proposed)
    assert len(times)==94 and prev==12300 and tally==73
    return dict(parent=seal['sealed'],extra=tally,links=0,**duration(times))


def public():
    saved,archive,proof=load_locked()
    raw,_,positions,frequency,graphs,table,days=archive
    checks={}
    for primary,aux in DIRECTIONS:
        photos={tuple(x['key']):{k:x[k] for k in ('direct','more','audit')}
                for x in saved[primary]['photos']}
        checks[primary]={}
        for mode in GRAPHS:
            times=[]
            for row,dec in zip(table,saved[primary]['decisions'][mode],strict=True):
                ks=lookup(row)
                graph=graphs[mode][tuple(ks)]
                edges=[(p,q) for p,v in graph.items() for q in v if p<q]
                current={c:positions[c] for c in ks}
                counts={c:[frequency[c,i] for i in range(len(current[c]))] for c in ks}
                clock={c:k[2] for c,k in ks.items()}
                main={c:raw[primary][k] for c,k in ks.items()}
                extra={c:raw[aux][k] for c,k in ks.items()}
                expect={c:photos[k] for c,k in ks.items()}
                verify(times,current,edges,clock,counts,main,extra,graph,expect,dec)
            assert len(times)==proof['bundles']
            checks[primary][mode]=duration(times)
            print(primary,mode,checks[primary][mode],flush=True)
    return dict(parent=proof['sealed'],variants=checks)


def run():
    record=dict(site=field(),public=public(),all_equal=True,operational=False,
                program=program('replay.py'),peak_mib=psutil.Process().memory_info().peak_wset/2**20)
    write(LAB/'replay.json',record)
    print(record['site'],record['peak_mib'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    run()
