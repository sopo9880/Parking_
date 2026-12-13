"""Bundle only whitelisted summaries and comparison tables. Offline, no copying directories."""
import csv
from pathlib import Path
import io
import sys
import json
import platform
import cv2
import numpy as np
import scipy
import psutil
from storage import PUBLIC,ROOT,SRC,PARENT,code,read,sha,save
from fit_only import BLIND,FILES,OUTPUT
from measure import seal
from field_fit import OUT,FITCODE,checked
from temporal_fit import FILE,PROG
from count_trial import MODES,STUDY,source


def tables(x):
    rows=[]
    for mode,v in x['counts']['scores'].items():
        for method,d in v.items():
            positions=d['positions']
            updates=d['previously_unlinked']
            q=d['all']
            u=q['total']
            fixed=q['labeled']
            detail=x['verification']['checks'][mode][method]
            re=detail['components']
            hits=detail['unrepeated_support']
            rows.append(dict(inputs=mode,method=method,scored=u['n'],all_mae=u['mae'],all_rmse=u['rmse'],
                all_count_exact=u['exact'],all_count_and_reference_set_agree=re['exact_and_correct'],
                errors_at_exact_count=re['cancellation'],referenced_mae=fixed['mae'],
                referenced_rmse=fixed['rmse'],referenced_count_exact=fixed['exact'],
                referenced_set_agree=re['matched_set'],missed_occupied=re['missed'],
                on_free=re['free'],remaining_duplicates=re['duplicates'],
                wrong_collapses=re['false_fusions'],unmapped_groups=re['unpaired'],
                same=positions['same'],different=positions['different'],unknown=positions['unverified'],
                new_same=updates['same'],new_wrong=updates['different'],new_unknown=updates['unverified'],
                affected=q['changes']['affected'],location_reductions=q['changes']['reduction'],
                lower_all=re['total_improved'],higher_all=re['total_worsened'],
                lower_referenced=re['labeled_improved'],higher_referenced=re['labeled_worsened'],
                distinct_photo_position_pairs=detail['unrepeated_picture_location_pairs'],
                both_occupied=hits.get('both_occupied',0),disagree=hits.get('inconsistent',0),
                same_minute_n=d['same_minute']['total']['n'],same_minute_mae=d['same_minute']['total']['mae']))
    yield 'comparison',rows
    rows=[]
    for case,z in [('static',x['result']['static']),*x['result']['dynamic'].items()]:
        for condition,u in z.items():
            k=u['counts']
            m=u.get('moving',{})
            a=u['baseline']
            b=u['grouped']
            rows.append(dict(scenario=case,condition=condition,n=a['n'],
                camera_pairs=u['fit']['totals']['camera_pairs'],accepted=u['fit']['reasons'].get('proposed',0),
                baseline_mae=a['mae'],grouped_mae=b['mae'],grouped_rmse=b['rmse'],
                grouped_exact=b['exact'],wrong_grouping_at_exact=k['wrong_but_count_exact'],
                same_id=k['same_id'],wrong_id=k['wrong_id'],available_pairs=k['pair_opportunities'],
                precision=u['pair_precision'],recall=u['pair_recall'],independent_moving=m.get('evaluated_distinct'),
                new_after_fit=m.get('unseen_initial_distinct'),sum_unseen=k['out_of_all_three']))
    yield 'simulated',rows
    rows=[]
    for point,d in x['offsets']['values'].items():
        for part,item in d.items():
            a=item['counts']
            rows.append(dict(proxy=point,condition=part,opportunities=a['possible'],
                same_id=a['recovered'],different_id_all_only=a.get('wrong'),
                observations=item['virtual_error_m']['n'],
                median_meters_simulated=item['virtual_error_m']['p50'],
                p95_meters_simulated=item['virtual_error_m']['p95'],
                worse_direction_px_median=item['worst_direction_px']['p50']))
    yield 'proxy',rows
    rows=[]
    for freq,data in x['field-change']['controls'].items():
        for key,r in data['pairs'].items():
            a,b=r['halves']
            t=x['field-control']['between'][freq]['pairs'][key]
            rows.append(dict(view_pair=key,sampling=freq,location_combinations=r['comparisons'],
                first_supported=a['passed'],next_supported=b['passed'],supported_both=r['repeated'],
                first_found_at_one_next=t['top1_second'],first_mutual_next=t['mutual_second'],
                first_adjusted_min=a['min_adjusted_p'],next_adjusted_min=b['min_adjusted_p'],
                strongest_reversal=t['scores']['maximum'],p95_reversal=t['scores']['p95'],
                fully_reversed=r['complete_reversal']))
    yield 'field',rows


def write_csv(rows):
    h=io.StringIO(newline='')
    w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return h.getvalue().encode('utf-8-sig')


def safe(x):
    banned={'id','ids','images','observations_private','frames','matrix','coords','boxes','anchors_private',
              'active','xyxy','entries','day','minutes','minute','path','hits','detections_private'}
    def scan(item):
        if isinstance(item,dict):
            for k,v in item.items():
                if k.lower() in banned:raise ValueError('Nonaggregate field '+k)
                scan(v)
        elif isinstance(item,list):
            if len(item)>24:
                raise ValueError('Long series')
            for z in item:scan(z)
        elif isinstance(item,str):
            if len(item)>125 or any(z in item.lower() for z in ('\\','/',':','@','http','private.')):
                raise ValueError('Unexpected free text')
    scan(x)


def load_verified():
    files=['views','layout-seal','result','diagnosis','offsets','real-seal','real-result',
      'temporal-seal','temporal-result',*(m+'-seal' for m in MODES),
      'counts','verification','probe','paired-boxes','field-change','field-control']
    s={f:read(ROOT/(f+'.json')) for f in files}
    lock=seal()
    assert s['result']['sealed']==s['diagnosis']['source']==lock['outputs']
    assert s['result']['score_code']==code('measure.py')
    assert s['views']['catalog_sha256']==sha(ROOT/'source.json')
    assert s['real-seal']['sealed']==sha(OUT)==s['real-result']['source']
    assert s['real-seal']['candidate_seal']==sha(ROOT/'real-candidates-private.json')
    assert s['real-seal']['sources']==code(*FITCODE)
    for k,h in s['real-seal']['parents'].items():
        assert checked(k)[1]==h
    assert s['temporal-seal']['code']==code(*PROG)
    assert s['temporal-result']['locked']==sha(FILE)==s['temporal-seal']['sealed']
    assert s['temporal-seal']['parent']==s['real-seal']['parents']['trios']
    for key,name in {'diagnosis':'oracle','offsets':'offsets'}.items():
        if key=='diagnosis':
            assert s[key]['code']==code(name+'.py')
        else:
            assert s[key]['program']==code(name+'.py')
    for k in MODES:
        v=s[k+'-seal']
        assert v['program']==code(*STUDY) and v['all_original_results_equal']
        assert v['sealed']==s['counts']['locked'][k]==sha(ROOT/(k+'-private.json'))
        assert v['source']==source(k)[1]
    for key,programs in {
         'field-change':['field_change','field_fit','storage'],'field-control':['field_control'],
         'verification':['verify_layout'],'probe':['probe','extend'],'paired-boxes':['instance_pairs'],
         'counts':['count_score'],'temporal-result':['temporal_score'],'real-result':['field_score']}.items():
        assert s[key]['program']==code(*(r+'.py' for r in programs)),key
    assert s['verification']['compared']==sha(ROOT/'counts.json')
    assert s['field-change']['sealed']==s['field-control']['sealed']==sha(ROOT/'changes-private.json')
    assert s['paired-boxes']['archived']==s['counts']['locked']['ordinary']
    assert s['probe']['sealed_input']==s['paired-boxes']['detections']==source('original')[1]
    assert s['offsets']['source']==s['views']['evaluation_sha256']
    s['definitions']=dict(base_commit=PARENT,operator_setup=False,production=False,
           new_training=False,site_unique_count=None,site_cross_camera_vehicle_accuracy=None,
           public_target='occupied_position_union',simulation_target='visible_vehicle_id_union',
           site_target='position_repeatability',image_pixels_exported=False,
           annotation_record=10084683,simulation_photographic_cameras=False)
    s['versions']=dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,
                           scipy=scipy.__version__,psutil=psutil.__version__)
    safe(s)
    return s


def run():
    data=load_verified()
    save(PUBLIC/'metrics.json',data)
    for name,rows in tables(data):
        (PUBLIC/(name+'.csv')).write_bytes(write_csv(rows))
        print(name,len(rows))
    print('Verified:',len(data),'sections, SHA256',sha(PUBLIC/'metrics.json'))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
