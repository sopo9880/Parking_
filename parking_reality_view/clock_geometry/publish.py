"""Export aggregate data only. Never glob the cache, footage or individual inference."""
import csv
import json
import re
from pathlib import Path

from base import REPORT, read, dump, CAMS, PAIRS

EXPORT = """clock control refresh integrity archive geometry seal opportunity field-coverage
synthetic triplets public-seal primary-public position road road-seal parking parking-seal
parking-groups-seal parking-detector three three-seal mismatch instance decomposition burden
eight-trial-seal reduced-trial-seal reduced verification field-video parking-video assist assist-seal order order-seal consensus consensus-seal steady-check""".split()
NAMES=dict(zip(CAMS,['좌상','좌하','우하']))


def safe(name, value):
    if name not in EXPORT:raise ValueError('Not an aggregate file')
    payload=json.dumps(value,ensure_ascii=False,allow_nan=False)
    if re.search(r'(?i)([a-z]:[\\/]|/users/|/home/|@|data:image|https?://|\.(mp4|jpg|png)|' +
                 r'"(file_name|xyxy|xywh|coordinates|homography|hull|track_id|vehicle_id|password|pixel_map)")',payload):
        raise ValueError('Private material in '+name)


def table(name,rows):
    with (REPORT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        for r in rows:w.writerow(r)


def site(data):
    g=data['geometry']
    rows=[]
    for fps in ('2','5'):
        for x,y in PAIRS:
            i,j=CAMS[x],CAMS[y]
            key=i+'__'+j
            v=g['frequencies'][fps][key]
            q=v['train']
            u=data['opportunity']['frequencies'][fps][key]
            h=u['holdout']
            w=v['movement']
            assert w['matched_frames']==h['matching_times'] or h['matching_times'] is None
            rows.append(dict(pair=NAMES[i]+' · '+NAMES[j],fps=int(fps),
                first_dev_coactive=u['fold1']['coactive'],second_dev_coactive=u['fold2']['coactive'],
                max_second_dev=u['fold2']['max_all_lags'],prototype=w['possible_H'],
                dev_pass=q['ok'],estimated_lag_s=q['lag_s'] if w['possible_H'] else None,
                test_coactive=h['coactive'],in_both=h.get('inside_both'),
                matched_instants=w['matched_frames'],blocks=w['blocks'],holm_p=w.get('holm'),
                time_pass=w.get('pass_time',False),line_pass=v['structure']['pass_lines'],
                pair_pass=g['connections'][key]['qualified']))
    return rows


def compact(data):
    t=data['three']; a=t['counts'];st=t['terms'];tot=st['guarded']['totals']
    p=data['parking'];hold=a['all']['results']
    nine=p['triplets']['all']['results']['guarded']
    weak=p['anchors']['links']['weak']['matched']
    result={k:v for k,v in hold.items()}
    result.update(nine=nine,consensus=data['consensus']['count'])
    def line(label,src,kind,n,domain,miss):
        return dict(method=label,anchors=n,local=src['local']['mae'],merged=src[kind]['mae'],
                    scored=domain,miss=miss)
    burdens=[]
    for label,test in [('8일 · 원본','eight'),('15일 · 원본',None),('15일 · 축소','reduced')]:
        if test:
            x=data['burden'][test]
            ln=line(label,x['scores'],'total',x['anchors'],x['scores']['known_count']['mae'],
                    x['totals']['missed_occupied'])
            links=x['links']
        else:
            ln=line(label,hold,'guarded',p['anchors']['locations'],
                 st['guarded']['matched_domain_diagnostic']['mae'],tot['missed_occupied'])
            links=t['links']['retained']['unique']
        burdens.append({**ln,**links})
    daily=[]
    for idx,day in enumerate(a['per_day'],1):
        y=day['results']
        daily.append(dict(day=idx,n=y['raw']['n'],**{k:v['mae'] for k,v in y.items()}))
    ext={}
    for name,values in [('Synthehicle O',data['triplets']['sets']['O']),('RoundaboutHD',data['road']['sets'])]:
        ext[name]=[dict(mode=k,mae=x['mae'],n=x['observations']['n'],links=x['observations']['kept'],
                        wrong=x['observations']['wrong'],recall=x['recall'],
                        exact_with_wrong=x['observations']['wrong_when_exact']) for k,x in values.items()]
    assist=data['assist']
    assisted={k:assist['scores'][k] for k in ('all','shared','same_minute','disagreed')}
    return dict(schema=1,unit='occupied_reference_slot_union_across_three_photos',
         matched_domain_for_diagnosis_only=True, input_days=15,evaluation_days=8,
         different_cameras_not_synchronized=True, predictions=result, series=daily,
         camera_triples=a['camera_triples'],span_minutes=a['span_minutes'],proposed=a['proposed'],
         disagreement=a['all']['summary']['disputed_sets'],same_minute=a['exact_minute']['results'],
         improvement=1-hold['guarded']['mae']/hold['local']['mae'],
         comparison=t['compare_local'],better=t['paired']['improved_vs_local'],worse=t['paired']['worse_vs_local'],
         order=data['order']['six'],order_check=data['steady-check'],locations=dict(weak=weak,consensus=data['consensus']['links']['retained'],nine=p['anchors']['links']['guarded']['matched'],
               guarded=t['links']['retained']['unique'],strict=t['links']['retained']['strict_unique']),
         burden=burdens,terms=st['guarded']['means'],totals=tot,
         diagnostic={k:x['matched_domain_diagnostic']['mae'] for k,x in st.items()},
         mismatches=data['mismatch']['incompatible'],instance=data['instance']['scores']['center/unlocated'],
         assist=assisted,distinct=assist['distinct_additions'],unmapped_extra=assist['added']['unmatched'],
         field=site(data),field_observations=data['field-coverage']['frequencies'],
         qualified=sum(r['qualified'] for r in data['geometry']['connections'].values()),
         clock_passes=sum(r['replicated'] for camera in data['clock']['views'].values() for r in camera),
         clock_patches=sum(map(len,data['clock']['views'].values())),site_facility_count=None,
         site_vehicles_identified=None, common_metric_position=None, controls=ext)


def main():
    REPORT.mkdir(exist_ok=True,parents=True)
    folder=REPORT/'metrics'
    folder.mkdir(exist_ok=True)
    data={n:read(n+'.json') for n in EXPORT}
    for name,row in data.items():safe(name,row)
    obj=compact(data)
    for name,row in data.items():dump(name+'.json',row,folder)
    dump('metrics.json',obj,REPORT)
    rows=[]
    for k,x in obj['predictions'].items():
        lab=obj['locations'].get(k,{})
        keys='n mean_reference mean_prediction mae rmse bias exact within_one under over max_absolute'.split()
        rows.append(dict(method=k,**{n:x[n] for n in keys},
                   **{n:lab.get(n) for n in ['proposals','same','different','unverified']},
                   exact_sets=round(x['n']*x['exact'])))
    table('comparison.csv',rows)
    table('order.csv',[dict(order=k,mae=v['result']['mae'],changed=v['different_from_original'],
        **{i:v['classification'].get(i,0) for i in ['same','different','unverified']},
        schedule_changed=v['schedule_only']['affected']) for k,v in data['order']['all_orders'].items()])
    table('by-day.csv',obj['series'])
    table('input.csv',obj['burden'])
    table('field.csv',obj['field'])
    table('other-views.csv',[dict(subset=k,positive=x['counts']['occupied'],negative=x['counts']['free'],
           direct_hit=x['counts'].get('direct_tp',0),direct_false=x['counts'].get('direct_fp',0),
           additional_hit=x['counts'].get('extra_occupied',0),additional_false=x['counts'].get('extra_free',0),
           direct_coverage=x['direct']['positive_coverage'],both_coverage=x['union']['positive_coverage'],
           extra_precision=x['extra_precision']) for k,x in data['assist']['scores'].items()])
    table('controls.csv',[dict(dataset=q,**s) for q,v in obj['controls'].items() for s in v])
    table('triples.csv',[dict(views=k,samples=v['n'],**{s:v[s+'_abs']/v['n'] for s in ('local','guarded','nine')})
           for k,v in data['three']['per_triple'].items()])
    path=Path(__file__).with_name('dashboard.html')
    if path.exists():
        template=path.read_text(encoding='utf8')
        assert template.count('__DATA__')==1
        (REPORT/'index.html').write_text(template.replace('__DATA__',
            json.dumps(obj,allow_nan=False,ensure_ascii=False).replace('<',r'\u003c')),encoding='utf8')
    print('exported',len(data),'aggregates and 8 tables',obj['clock_passes'],obj['improvement'])


if __name__=='__main__':main()
