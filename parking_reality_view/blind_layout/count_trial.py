"""Frozen replays of the actual three-picture bundles with the added hypotheses."""
from itertools import combinations
from time import perf_counter
import psutil
import numpy as np

from storage import ROOT, read, save, code, sha, private_dir
from field_fit import checked, CLOCK, REPORTS
from extend import edge_set, supplement
from temporal_fit import OPTIONS, FILE
from parking_groups import snapshot
from three import validate, assemble
from parking_infer import N_SHUFFLE, SEED, matrix, mutual, max_statistic
from burden import camera_data

MODES=('ordinary','steady','eight','reduced')
METHODS=('base',*OPTIONS)
STUDY=('count_trial.py','extend.py','temporal_fit.py','field_fit.py','layout.py','storage.py')
INPUTS={
 'steady':('consensus-local.json','consensus-seal','output'),
 'eight':('eight-trial-local.json','eight-trial-seal','seal'),
 'reduced':('reduced-trial-local.json','reduced-trial-seal','seal'),
 'original':('parking-boxes-local.json','parking-detector','sha_cache'),
 'smaller':('reduced-boxes-local.json','reduced','cached'),
}


def source(mode):
    if mode=='ordinary':
        return checked('trios')
    path,meta,key=INPUTS[mode]
    digest=sha(CLOCK/path)
    if digest!=read(REPORTS/'clock-geometry'/'metrics'/(meta+'.json'))[key]:
        raise ValueError('Prior experiment changed')
    return read(CLOCK/path),digest


def calc_trials(mode, data, parent):
    """Re-create the correct per-triplet proposals. Do not borrow union across cameras."""
    key='original' if mode=='eight' else 'smaller'
    raw,h=source(key)
    n=8 if mode=='eight' else 15
    train=sorted({r['day'] for r in raw})[:n]
    rows=validate([z for z in raw if z['day'] in train])
    assert set(train).isdisjoint(data['test_days'])
    nodes={i:camera_data(rows,train,i) for i in range(1,10)}
    for i,v in nodes.items():
        assert np.array_equal(v.boxes,data['positions'][str(i)])
    rng=np.random.default_rng(SEED)
    orders={i:rng.random((N_SHUFFLE,n)).argsort(1) for i in nodes}
    candidates={}
    for a,b in combinations(nodes,2):
        s,t=nodes[a].traces,nodes[b].traces
        matrices=[matrix(p,q) for p,q in zip(s,t,strict=True)]
        ok=np.logical_and.reduce([mutual(m) for m in matrices])
        links=[(int(i),int(j),float(matrices[0][i,j])) for i,j in zip(*np.where(ok))]
        candidates[a,b]=links,max_statistic(s[0],t[0],orders[a],orders[b])
    models={}
    for k,item in parent['models'].items():
        views=item['views']
        models[k]=assemble({v:nodes[v] for v in views},{p:candidates[p] for p in combinations(views,2)},train)
    assert set.union(*(edge_set(m['retained']) for m in models.values()))==edge_set(
                  [(r['a'],r['b']) for r in data['associations']])
    return models,h


def replay(mode):
    start=perf_counter()
    data,digest=source(mode)
    parent,old=source('ordinary')
    model_hash=old
    if mode=='ordinary':
        models=data['models']
        expected=[t['guarded'] for t in data['table']]
    elif mode=='steady':
        models={k:{**r,'retained':data['models'][k]['retained']} for k,r in parent['models'].items()}
        expected=[x['result'] for x in data['counts']]
    else:
        models,model_hash=calc_trials(mode,data,parent)
        expected=[t['guarded'] for t in data['table']]
    table=parent['table'] if mode=='steady' else data['table']
    tick=perf_counter()
    old_inputs=read(FILE) if mode=='ordinary' else {}
    if old_inputs:
        assert sha(FILE)==read(ROOT/'temporal-seal.json')['sealed']
    edges={}
    conflicts={}
    for k,v in models.items():
        edges[k]=dict(base=v['retained'])
        conflicts[k]={}
        for method in OPTIONS:
            add,blocked=supplement(v,method)
            if old_inputs:
                assert edge_set(add)==edge_set(old_inputs[k][method]['eligible'])
            edges[k][method]=v['retained']+add
            conflicts[k][method]=blocked
    prepared=perf_counter()
    outputs=[]
    speeds=[]
    for row,ref,p in zip(table,expected,parent['table'],strict=True):
        assert all(row[n]==p[n] for n in ('day','cameras','minutes'))
        key='-'.join(map(str,row['cameras']))
        now=set(map(tuple,row['active']))
        assert len(now)==row['local']
        timers=perf_counter()
        group={n:snapshot(now,[(tuple(a),tuple(b)) for a,b in links]) for n,links in edges[key].items()}
        speeds.append((perf_counter()-timers)*1000)
        assert group['base']['count']==ref['count']
        assert edge_set(group['base']['edges'])==edge_set(ref['edges'])
        assert all(g['count']<=ref['count'] and edge_set(ref['edges'])<=edge_set(g['edges']) for g in group.values())
        outputs.append(group)
    positions={c:locations for m in models.values() for c,locations in m['locations'].items()}
    output=dict(edges=edges,conflicts=conflicts,table=outputs,positions=positions)
    bundle=save(ROOT/(mode+'-private.json'),output)
    proof=dict(mode=mode,program=code(*STUDY),parent=old,source=digest,derived=model_hash,
            sealed=bundle,all_original_results_equal=True,predictions=len(outputs),
            configuration_seconds=tick-start,extension_seconds=prepared-tick,
            snapshot_five_ms_p50_p95_p99=np.percentile(speeds,[50,95,99]).tolist(),
            memory_mib=psutil.Process().memory_info().peak_wset/2**20,seconds=perf_counter()-start)
    save(ROOT/(mode+'-seal.json'),proof)
    print('Reconciled',mode,len(outputs),round(proof['seconds'],2),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    private_dir()
    for mode in MODES:
        replay(mode)
