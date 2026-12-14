"""Export only aggregate metrics, public-asset provenance, code hashes and environment costs."""
from settings_local import (STORE,STUDY,REPORT,METHODS,NAMES,save,read,hashes,sha,checked,np)
from direct import SOURCES,restore,paths
from capture import files
from pklot import SPLIT_LOCK
from quality import ADAPTED,files_for
from freeze import LOCK,verify
from head_control import PANEL,HEAD
from collections import Counter
import csv
import io

BASELINE='ba36dbe773be4906046a875c35c032ada42831fc'
PREREG='3efaf7d'
NAMES={**NAMES,HEAD:'YOLO26m NMS','old':'기존 원본 보관분','car':'A 중 car만'}
DIRECT=('A','B','B_NMS','C','C960','D','E','F')


def resources():
    out={}
    for method in PANEL:
        rec={}
        for src in SOURCES:
            lock=restore(method,src)
            cost=lock['cost']
            model=lock['config']['model']
            assert 'model' not in rec or rec['model']==model
            rec['model']=model
            rec['versions']=lock['config']['versions']
            rec[src]=cost
        out[method]=rec
    train={}
    for name in 'DEF':
        src=read(STUDY/name/'result.json')
        assert src['sha']==out[name]['model']['weight_sha']
        c=Counter()
        for e in src['epochs']:c.update(e['counts'])
        times=[e['cost']['seconds'] for e in src['epochs']]
        costs=[e['cost'] for e in src['epochs']]
        train[name]=dict(src,seconds=sum(times),peak_torch_mib=max(x['peak_torch_mib'] for x in costs),
                         peak_process_mib=max(x['peak_process_mib'] for x in costs),counts=c)
        assert len(times)==6 and c['images']==4608
    assert train['E']['counts']['degrade']==train['F']['counts']['degrade']
    trials={m:read(files_for(m)[1])['usage'] for m in ADAPTED}
    return dict(detectors=out,train=train,stress=trials,
                capture={k:read(files(k)[3])['seconds'] for k in SOURCES})


def tabular(filename,rows):
    buf=io.StringIO()
    columns=list(dict.fromkeys(k for r in rows for k in r))
    w=csv.DictWriter(buf,fieldnames=columns,lineterminator='\n')
    w.writeheader()
    for row in rows:
        assert all(not isinstance(x,(list,tuple,dict)) for x in row.values())
        w.writerow(row)
    (REPORT/filename).write_text(buf.getvalue(),encoding='utf-8-sig',newline='\n')


def csvs(m,r):
    tabular('positions.csv',[dict(scope=ds,method=k,**v) for ds,z in m['public'].items()
                             for k,v in z.items()])
    tabular('camera-counts.csv',[dict(period=group,method=k,scope=label,
                       **{f:a for f,a in met.items() if f!='transitions'},**{'delta_'+f:a for f,a in met['transitions'].items()})
              for group,arms in m['site']['counts'].items() for k,entry in arms.items()
              for label,met in zip(['top_left','bottom_left','bottom_right','pooled','panel_sum'],
                                    [*entry['cameras'],entry['pooled'],entry['panel_sum']],strict=True)])
    tabular('triples.csv',[dict(method=k,**s['account'],
                         **{part+'_'+f:a for part in ('raw','mapped') for f,a in s[part].items()})
                         for k,s in m['cnr_three']['results'].items()])
    tabular('compute.csv',[dict(method=k,source=src,parameters=z['model']['n_params'],
                             weight_bytes=z['model']['bytes'],**{f:a for f,a in z[src].items() if not isinstance(a,(list,dict))},
                             **dict(zip(['p50_ms','p95_ms','p99_ms'],z[src]['detector_ms_p50_p95_p99'],strict=True)))
                           for k,z in r['detectors'].items() for src in SOURCES])


def build():
    verify()
    REPORT.mkdir(exist_ok=True,parents=True)
    parts={}
    for key in ['public-result','transfer-result','evidence-result','quality-result','independent']:
        part=read(STORE/(key+'.json'))
        assert part['parent']==sha(LOCK) and part['code']==hashes(*part['code'])
        parts[key]=part
    shared,extra=parts['public-result'],parts['transfer-result']
    data=dict(parent=BASELINE,protocol=PREREG,observation_sha256=sha(LOCK),
              definitions=dict(holdout='development',eligible_methods=METHODS[1:],diagnostic_head=HEAD,
                   direct_order=DIRECT,labels=NAMES,confidence=.25,iou=.50,strict_iou=.75,
                   local_window='124 simultaneous panel triples on 10s grid, 42 position timestamps',
                   same_camera_time='PUCPR and UFPR04 later days',camera_shift='UFPR05',site_transfer=False),
              public=shared['metrics'],site=extra['site'],cnr_three=extra['cnr'],
              gates=shared['decisions'],original_check=shared['archive_check'],blind_reference=shared['proof'])
    costs=resources()
    seal=read(LOCK)
    pk=read(SPLIT_LOCK)
    proof=dict(model_inputs=seal['direct'],secondary_inputs=seal['low_resolution'],map=seal['map_code'],
               split={k:pk[k] for k in ['sources','splits','sizes','unique','code']},
               source_sha=sha(SPLIT_LOCK),field_geometry='automatic 864 by 486',
               map_application=seal['summary'],
               scoring={k:v['code'] for k,v in parts.items()},export=hashes('aggregate.py'))
    outputs={'metrics':data,'compute':costs,'checks':parts['independent'],'provenance':proof,
             'sensitivity':parts['evidence-result'],'quality':parts['quality-result'],
             'public-groups':shared['public_units']}
    for stem,v in outputs.items():
        save(REPORT/(stem+'.json'),v,True)
    csvs(data,costs)
    print('Published aggregate stages',list(outputs))


if __name__=='__main__':
    build()
