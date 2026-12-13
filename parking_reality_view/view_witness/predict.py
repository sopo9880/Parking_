"""Generate all proposals and freeze before comparing to any label."""
from collections import Counter
from time import perf_counter
import numpy as np
import psutil

from record import HERE, METRICS, LAB, digest, program, read, write, prepare
from base import OUT
from witness import (POLICIES, adjacency, compare_local, decide, active_groups, nodes)

FILES = {
    'full':('parking-boxes-local','parking-detector','sha_cache'),
    'small':('reduced-boxes-local','reduced','cached'),
    'image':('parking-inference-local','parking-seal','output'),
    'standard':('three-local','three-seal','sealed'),
    'consensus':('consensus-local','consensus-seal','output')}
DIRECTIONS = (('full','small'),('small','full'))
GRAPHS = ('standard','consensus')
SOURCE = ('witness.py','predict.py','record.py','PROTOCOL_ko.md')
FROZEN = LAB/'frozen-private.json'


def capture(r):
    return (r['cam'],r['day'],r['minute'])


def lookup(row):
    return {c:(c,row['day'],t) for c,t in zip(row['cameras'],row['minutes'],strict=True)}


def archives():
    data = {}
    hashes = {}
    for k,(name,metadata,key) in FILES.items():
        path = OUT/(name+'.json')
        hashes[k] = digest(path)
        if read(METRICS/(metadata+'.json'))[key]!=hashes[k]:
            raise ValueError('Parent data changed: '+k)
        data[k] = read(path)
    full, small = [read(METRICS/(k+'.json')) for k in ('parking-detector','reduced')]
    assert full['config']==small['settings']
    assert full['sha_weights']==small['detector_hash']
    assert full['sha_inputs']==small['input_hash']
    assert full['images']==small['images']==len(data['small'])==len(data['full'])
    raw = {s:{capture(r):r['boxes'] for r in data.pop(s)} for s in ('full','small')}
    assert len(raw['full'])==full['images'] and raw['full'].keys()==raw['small'].keys()
    days = sorted({d for c,d,m in raw['full']})
    fit, test = days[:15],days[15:]
    assert test==data['image']['test_days'] and fit==data['image']['fit_days']
    hist = data['image']['cameras']
    locations = {int(k):v['centers'] for k,v in hist.items()}
    freq = {c:[0]*len(locations[c]) for c in locations}
    for name, rec in hist.items():
        for f in rec['frames']:
            if f['day'] in fit:
                for i,_ in f['hits']:
                    freq[int(name)][i]+=1
    history = {(c,i):n for c,counts in freq.items() for i,n in enumerate(counts)}
    graphs = {s:{} for s in GRAPHS}
    for k,m in data['standard']['models'].items():
        assert m['days']==fit
        for v in m['views']:
            assert m['locations'][str(v)]==locations[v]
        views=tuple(m['views'])
        for graph in GRAPHS:
            graphs[graph][views]=adjacency(views,data[graph]['models'][k]['retained'])
    table = data['standard']['table']
    for row,steady in zip(table,data['consensus']['counts'],strict=True):
        assert row['day'] in test
        row['consensus_count']=steady['result']['count']
    return raw,hashes,locations,history,graphs,table,test


def make(records):
    start=perf_counter()
    raw,hashes,locations,history,graphs,table,test=records
    output={}
    meta={}
    keys=sorted(k for k in raw['full'] if k[1] in test)
    for main,aux in DIRECTIONS:
        t0=perf_counter()
        local={k:compare_local(locations[k[0]],raw[main][k],raw[aux][k]) for k in keys}
        audit=Counter()
        for v in local.values():
            audit.update(v['audit'])
        elapsed=perf_counter()-t0
        summaries={}
        models={}
        for graph in GRAPHS:
            times=[]
            rows=[]
            counts=Counter()
            for r in table:
                views=tuple(r['cameras'])
                g=graphs[graph][views]
                inputs={c:local[k] for c,k in lookup(r).items()}
                clock=dict(zip(views,r['minutes'],strict=True))
                before=perf_counter()
                state=decide(inputs,g,clock,history)
                times.append((perf_counter()-before)*1000)
                active=nodes(inputs,'direct')
                current=active_groups(active,g)['count']
                if main=='full':
                    assert active==set(map(tuple,r['active']))
                    expected=r['guarded']['count'] if graph=='standard' else r['consensus_count']
                    assert current==expected
                for m in ('C','Cpast'):
                    assert active_groups(active|state[m],g)['count']==current
                counts.update({k:len(v) for k,v in state.items()})
                rows.append({k:sorted(v) for k,v in state.items()})
            summaries[graph]=dict(additions=dict(counts),decision_ms=np.percentile(times,[50,95,99]))
            models[graph]=rows
        output[main]=dict(photos=[dict(key=k,**local[k]) for k in keys],decisions=models)
        meta[main]=dict(audit=dict(audit),photos=len(keys),local_seconds=elapsed,comparisons=summaries)
    duration=perf_counter()-start
    return output,dict(parent=hashes,program=program(*SOURCE),details=meta,bundles=len(table),
            days=len(test),seconds_excluding_io=duration,
            peak_process_mib=getattr(psutil.Process().memory_info(),'peak_wset',None)/2**20
                 if hasattr(psutil.Process().memory_info(),'peak_wset') else None)


def load_locked():
    seal=read(LAB/'seal.json')
    if seal['sealed']!=digest(FROZEN) or seal['program']!=program(*SOURCE):
        raise ValueError('Cannot evaluate a changed prediction')
    inputs=archives()
    assert inputs[1]==seal['parent']
    return read(FROZEN),inputs,seal


def run():
    prepare()
    output,seal=make(archives())
    seal['sealed']=write(FROZEN,output,compact=True)
    write(LAB/'seal.json',seal)
    print('Sealed',seal['sealed'],seal['bundles'],seal['details'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Re-enable assertions')
    run()
