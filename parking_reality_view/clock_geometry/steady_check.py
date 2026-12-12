"""Actually rebuild the first order-sensitive configuration after all six relabelings."""
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from base import read, dump, OUT, sha
from parking_detect import FEATURES
from steady import ROBUST, PREDICTED, OPTIONS, fit_steady, observe_steady


def standalone(rows,latest):
    def write(f,items):
        f.write_text(''.join(json.dumps(x)+'\n' for x in items),encoding='utf8')
    with TemporaryDirectory(dir=OUT) as path:
        here=Path(path)
        f=here/'in.jsonl'
        model=here/'locations.json'
        sample=here/'current.json'
        cmd=[sys.executable,str(Path(__file__).with_name('steady.py'))]
        write(f,rows)
        subprocess.run(cmd+['build','--model',model,'--observations',f],check=True)
        write(f,latest)
        subprocess.run(cmd+['snapshot','--model',model,'--observations',f,'--output',sample],check=True)
        return json.loads(model.read_bytes()),json.loads(sample.read_bytes())


def run():
    start=perf_counter()
    sealed=read('consensus-seal.json')
    assert sha(OUT/ROBUST)==sealed['output'] and sha(OUT/PREDICTED)==sealed['base']
    assert sha(OUT/FEATURES)==read('three-seal.json')['source']
    data=read(ROBUST)
    base=read(PREDICTED)
    key=min(k for k,v in data['models'].items() if v['unstable'])
    proposed=data['models'][key]
    original=base['models'][key]
    tri=original['views']
    records=[r for r in read(FEATURES) if r['cam'] in tri]
    samples=[(row,x) for row,x in zip(base['table'],data['counts'],strict=True) if row['cameras']==tri]
    reps=0
    costs=[]
    for i,opt in enumerate(OPTIONS):
        t=perf_counter()
        renumber=dict(zip(tri,opt))
        inverse=dict(zip(opt,tri))
        rows=[dict(r,cam=renumber[r['cam']]) for r in records]
        dev=[r for r in rows if r['day'] in original['days']]
        entries={(r['cam'],r['day'],r['minute']):r for r in rows}
        def inputs(point):
            return [entries[renumber[c],point['day'],m] for c,m in zip(tri,point['minutes'])]
        if not i:
            model,out=standalone(dev,inputs(samples[0][0]))
            assert out==json.loads(json.dumps(observe_steady(model,inputs(samples[0][0]))))
        else:model=fit_steady(dev)
        costs.append(perf_counter()-t)
        for c in tri:
            assert model['locations'][str(renumber[c])]==original['locations'][str(c)]
        for name in ('retained','unstable'):
            observed={tuple(sorted((inverse[c],j) for c,j in e)) for e in model[name]}
            expected={tuple(map(tuple,e)) for e in proposed[name]}
            assert observed==expected
        for point,value in samples:
            result=observe_steady(model,inputs(point))
            assert value['result']['count']==result['candidate_location_count']
            assert value['order_sensitivity']==result['order_sensitivity']
            assert result['facility_total'] is None and result['unique_vehicles'] is None
            reps+=1
        print('verified build',1+i,round(costs[-1],2),'s',flush=True)
    dump('steady-check.json',dict(configuration=key,six_builds_s=costs,
          elapsed_s=perf_counter()-start,observations=reps,bundles=len(samples),
          unstable_pairs=len(proposed['unstable']),cli_build_and_snapshot=True,changed=0))


if __name__=='__main__':run()
