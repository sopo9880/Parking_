"""Reconcile the locally sealed observational chain. Does not infer or score any new identity."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import platform
import shutil
import subprocess
import sys
import unittest

import cv2 as cv
import numpy as np
import scipy
import psutil

from base import OUT, sha, read, dump, CAMS, PAIRS, CACHE
from align import grid, inside, link, valid, weights
from site_trial import field, restore
from parking_detect import DEFAULT, FEATURES, SYSTEM
from parking_infer import OUTFILE
from parking_groups import GROUPS
from three_trial import PREDICTED
from reduced import REDUCED
from archive import source
import test_study

CODE=Path(__file__).resolve().parent


def stable(name,digest):
    if not (OUT/name).is_file() or sha(OUT/name)!=digest:
        raise ValueError('Local output changed: '+name)


def check_site():
    s=read('seal.json')
    for key,value in s['outputs'].items():stable(key,value)
    if s['weights']!=sha(CACHE/'detections.jsonl'):raise ValueError('Detector hash changed')
    stable('cell-energy-local.npy',read('refresh.json')['integrity'])
    stable('clock-patches-local.npy',read('clock-extract-local.json')['patches_hash'])
    stable('field-observations-local.json',read('field-coverage.json')['record_hash'])
    result=read('geometry.json')
    audited=0
    for fps in (2,5):
        suffix=field('test',fps)
        models=restore(f'geometry-{fps}-local.json')['fits']
        for i,j in PAIRS:
            key=CAMS[i]+'__'+CAMS[j]
            row=result['frequencies'][str(fps)][key]['movement']
            m=models[key];a=suffix[i];b=suffix[j]
            if not valid(m['H']):
                assert not row['considered']
                continue
            hit=Counter();count=0
            p,q=m['supports']
            for idx,t in enumerate(grid(len(a),fps)):
                u,v=a[t],b[t+m['lag']]
                x,y=link(u[inside(p,u)],v[inside(q,v)],m['H'])
                if len(x):
                    count+=len(x)
                    hit[idx//(20*fps)]+=1
            assert (count,sum(hit.values()),len(hit))==(row['matches'],row['matched_frames'],row['blocks'])
            audited+=1
    return audited


def sealed():
    seals=read('public-seal.json')['digests']|read('road-seal.json')['digests']
    n=0
    for k,v in seals.items():
        stable('pairs-private/'+k,v)
        n+=len(read('pairs-private/'+k)['pairs'])
    assert len(seals)==26
    stable(FEATURES,read('parking-detector.json')['sha_cache'])
    stable(REDUCED,read('reduced.json')['cached'])
    stable(OUTFILE,read('parking-seal.json')['output'])
    stable(GROUPS,read('parking-groups-seal.json')['seal'])
    stable(PREDICTED,read('three-seal.json')['sealed'])
    for key in ('eight','reduced'):
        stable(key+'-trial-local.json',read(key+'-trial-seal.json')['seal'])
    assert read('parking-detector.json')['sha_inputs']==read('reduced.json')['input_hash']
    return n


def three():
    rows=read(PREDICTED)
    summary=read('three.json')
    assert len(rows['models'])==84 and len(rows['table'])==summary['counts']['proposed']
    reference=read('cli-private/locations.json')
    schedule=[json.loads(s) for s in (OUT/'cli-private'/'bundles.jsonl').read_bytes().splitlines()]
    sample=[r for r in rows['table'] if r['cameras']==[1,2,3]]
    assert reference==rows['models']['1-2-3']
    for r,x in zip(sample,schedule,strict=True):
        assert r['day']==x['day'] and r['minutes']==x['minutes']
        assert r['guarded']['count']==x['candidate_location_count']
        assert x['unique_vehicles'] is None and x['physical_xy'] is None and x['facility_total'] is None
    n=0
    for r in rows['table']:
        comp={tuple(s):{tuple(s)} for s in r['active']}
        for i,j in r['guarded']['edges']:
            i,j=tuple(i),tuple(j)
            assert i[0]!=j[0]
            comp[i].add(j);comp[j].add(i)
        assert all(len({v for v,j in item})==len(item) and all(comp[k]==item for k in item) for item in comp.values())
        assert len({frozenset(v) for v in comp.values()})==r['guarded']['count']
        n+=1
    for mode,term in summary['terms'].items():
        v=term['totals']
        assert term['n']==summary['counts']['scored']
        assert v['total']-v['truth']==(v['unknown_only']+v['seen_on_free']+v['remaining_duplicates']-
                           v['missed_occupied']-v['collapsed_different'])
        assert v['total']==v['known_count']+v['unknown_only']
    return dict(sets=n,standalone_sets=len(sample),verified_splits=3)


def image_cli(root,weights_path):
    # Actual photo input on a selected first, complete three-view time. Never expose frames.
    first=json.loads((OUT/'cli-private'/'bundles.jsonl').read_bytes().splitlines()[0])
    with TemporaryDirectory(dir=OUT) as folder:
        tmp=Path(folder)
        for c,t in enumerate(first['minutes'],1):
            f=next((root/f'camera{c}').rglob(first['day']+f'_{t//60:02d}_{t%60:02d}_00.jpg'))
            target=tmp/'frames'/f'camera{c}'
            target.mkdir(parents=True)
            shutil.copyfile(f,target/f.name)
        proc=subprocess.run([sys.executable,str(CODE/'run_three.py'),'--folder',str(tmp/'frames'),
                    '--weights',str(weights_path),'--output',str(tmp/'trial')],check=True,capture_output=True)
        got=json.loads((tmp/'trial'/'bundles.jsonl').read_bytes())
        assert got['status']=='insufficient_dates' and got['candidate_location_count'] is None
        assert got['by_camera_xyxy']==first['by_camera_xyxy']
        assert got['raw_box_sum']==first['raw_box_sum']
    return True


def run(args):
    tests=unittest.defaultTestLoader.loadTestsFromModule(test_study)
    report=unittest.TextTestRunner().run(tests)
    if not report.wasSuccessful() or not __debug__:raise ValueError('Tests or Python assertions disabled')
    item=dict(unit_tests=report.testsRun,site_brute_force=check_site(),anonymous_public_pairs=sealed(),
              three=three(),jpeg_cli=image_cli(args.frames,args.weights) if args.check_cli else None,
              environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                      opencv=cv.__version__,psutil=psutil.__version__,system=platform.system()))
    print(item)
    dump('verification.json',item)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check-cli',action='store_true')
    parser.add_argument('--frames',type=Path,default=DEFAULT)
    parser.add_argument('--weights',type=Path,default=SYSTEM/'yolov8m.pt')
    run(parser.parse_args())
