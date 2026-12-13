"""Separate check of the user-facing API against sealed held-out predictions.

No occupancy annotations. Select ALL changed triples and one unchanged
triple for a serialization/replay test, never for accuracy reporting.
"""
from datetime import date
from time import perf_counter
from tempfile import TemporaryDirectory
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import psutil
from extend import build, snapshot, edge_set
from storage import ROOT, SRC, read, save, sha, code, private_dir
from field_fit import checked
from count_trial import source


def write_input(file, rows):
    file.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows),encoding='utf-8-sig')


def command(task,file,target,model=None):
    args=[sys.executable,str(SRC/'extend.py'),task,'--jsonl',str(file),'--out',str(target)]
    if model:
        args+=['--model',str(model)]
    subprocess.run(args,check=True)
    return read(target)


def check(result, row, expected):
    for name,m in [('original','base'),('updated','bottom_plane')]:
        k=result[name]
        assert k['candidate_location_count']==expected[m]['count']
        assert edge_set(k['active_links'])==edge_set(expected[m]['edges'])
        assert {(s['camera'],s['anchor']) for s in k['active_locations']}==set(map(tuple,row['active']))
        assert all(k[q] is None for q in ('unique_vehicles','facility_total','physical_xy'))
        assert k['raw_box_sum']==row['raw']
    return result['incremental_locations_removed']


def operate(data,rows,predictions):
    train=sorted({r['day'] for r in data})[:15]
    by_id={(r['cam'],r['day'],r['minute']):r for r in data}
    assert len(by_id)==len(data)
    frames={}
    for row,p in zip(rows,predictions['table'],strict=True):
        assert row['day']>max(train)
        k='-'.join(map(str,row['cameras']))
        frames.setdefault(k,[]).append((row,p))
    chosen=sorted(k for k,v in predictions['edges'].items()
                   if edge_set(v['bottom_plane'])!=edge_set(v['base']))
    assert chosen
    changed=len(chosen)
    chosen.append(next(k for k in sorted(frames) if k not in chosen))
    latencies=[]
    date_seconds=[]
    extra_seconds=[]
    disk=[]
    uses=0
    cli_ok=False
    input_count=0
    with TemporaryDirectory(dir=ROOT) as folder:
        temp=Path(folder)
        for k in chosen:
            views=set(map(int,k.split('-')))
            raw=[r for r in data if r['cam'] in views and r['day'] in train]
            input_count+=len(raw)
            build_model,perf=build(raw)
            path=temp/'model.json'
            save(path,build_model)
            model=read(path)
            disk.append(path.stat().st_size)
            date_seconds.append(perf['date_evidence_seconds'])
            extra_seconds.append(perf['geometry_seconds'])
            links=model['source']['retained']
            assert edge_set(links)==edge_set(predictions['edges'][k]['base'])
            assert edge_set(links+model['additional'])==edge_set(predictions['edges'][k]['bottom_plane'])
            for row,p in frames.get(k, []):
                now=[by_id[c,row['day'],t] for c,t in zip(row['cameras'],row['minutes'],strict=True)]
                start=perf_counter()
                result=snapshot(model,now)
                latencies.append((perf_counter()-start)*1e3)
                n=check(result,row,p)
                uses+=n
                if n and not cli_ok:
                    write_input(temp/'train.jsonl',raw)
                    write_input(temp/'now.jsonl',now)
                    command('initialize',temp/'train.jsonl',temp/'persist.json')
                    cli=command('now',temp/'now.jsonl',temp/'out.json',temp/'persist.json')
                    assert check(cli,row,p)==n
                    cli_ok=True
        assert cli_ok
    return dict(modified_combinations=changed,modified_with_snapshots=sum(k in frames for k in chosen[:-1]),
                unchanged_control=1,snapshots=len(latencies),
                matches=len(latencies),initialization_rows_including_reuse=input_count,extra_collapses=uses,
                jsonl_cli_verified=cli_ok,date_fit_s_sum=sum(date_seconds),geometry_fit_s_sum=sum(extra_seconds),
                model_bytes_range=[min(disk),max(disk)],
                two_estimates_ms_p50_p95_p99=np.percentile(latencies,[50,95,99]).tolist(),
                two_estimates_ms_mean=float(np.mean(latencies)))


def run():
    private_dir()
    raw,digest=source('original')
    table=source('ordinary')[0]['table']
    name=ROOT/'steady-private.json'
    assert sha(name)==read(ROOT/'steady-seal.json')['sealed']
    out=operate(raw,table,read(name))
    first=checked('first')[0]['samples'][0]
    # Relative day code because this private cache represents only one recording.
    rows=[dict(cam=int(k),day=date.min.isoformat(),minute=0,boxes=vs)
             for k,vs in first['by_camera_xyxy'].items()]
    single,_=build(rows)
    trial=snapshot(single,rows)
    assert trial['original']['status']=='insufficient_dates' and trial['updated'] is None
    assert trial['original']['raw_box_sum']==sum(len(r['boxes']) for r in rows)
    out.update(field_recording_status=trial['original']['status'],
        one_date_boxes=trial['original']['raw_box_sum'],field_unique_count=None,
        program=code('probe.py','extend.py'),sealed_input=digest,
        working_set_peak_mib=psutil.Process().memory_info().peak_wset/2**20)
    print(out)
    save(ROOT/'probe.json',out)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
