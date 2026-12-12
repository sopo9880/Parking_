"""Create an aggregate-only static dashboard and CSVs. Never copy frames or per-observation files."""
import csv
import json
from pathlib import Path
import re

from transfer import ROOT, dump, checksum

HERE=Path(__file__).resolve().parent
REPORT=HERE.parent/'reports'/'temporal-overlap'
ALLOWED=('field','diagnostics','windows','windows-seal','identity','epfl','epfl_crop',
         'crop','crop_audit','complement','trigger')
PRIVATE={'records','camera_centers','video','source_path','log','tracks','coords','roi','targets','image',
         'detections_local','choices','trajectory','annotator','personal','file_path','history_labels'}
LANG=dict(top_left='좌상',bottom_left='좌하',bottom_right='우하')


def check(value):
    if isinstance(value,dict):
        if PRIVATE.intersection(value):raise ValueError('Private record')
        for k,v in value.items():
            check(k)
            check(v)
    elif isinstance(value,list):
        if len(value)>10:raise ValueError('Long per-frame array')
        for item in value:check(item)
    elif isinstance(value,str):
        if len(value)>128 or re.search(r'(?:[<>]|://|[\\/]|\.mp4|\.jpg|\.png|@|users:)',value,re.I):
            raise ValueError('Unsupported field')
    elif not (value is None or isinstance(value,(int,float,bool))):
        raise ValueError('Not an aggregate')


def save(name,columns,records):
    with (REPORT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(columns)
        w.writerows(records)


def publish():
    REPORT.mkdir(exist_ok=True,parents=True)
    public={k:json.loads((ROOT/(k+'.json')).read_bytes()) for k in ALLOWED}
    assert public['crop']['decision_hash']==checksum(ROOT/'roi-local.npy')
    assert public['windows-seal']['sha256']==checksum(ROOT/'windows-local.npz')
    for a,file in [('decisions','epfl-rois-local.json'),('detections','epfl-detections-local.json')]:
        assert public['epfl_crop']['seal'][a]==checksum(ROOT/file)
    del public['crop']['resources']['media_sha256']
    for k,v in public.items():
        check(v)
        dump(k+'.json',v,REPORT)
    field=public['field']
    measurement=['both','blocks','fit_n','prior','global_only','transfer','over_global','lower','upper',
                 'over_rotated','min_leave_one_block','p_holm','pass_direction']
    save('directions.csv',['group','source','target',*measurement],
         [[k,*map(LANG.get,name.split('__')),*[r[x] for x in measurement]]
          for k in ['primary','no_boxes'] for name,r in field[k]['directions'].items()])
    window=public['windows']['directions']
    save('windows.csv',['source','target','gap_s','group','policy','positions','frames','empty_frames',
                         'hits','rate','no_previous_motion','no_previous_hits','min_gain_A','min_gain_B'],
         [[*map(LANG.get,name.split('__')),gap,kind,method,r['n'],r['frames'],r['empty'],s['hits'],
           s['rate'],r['no_motion_before'],s['cold_hits'],s['min_over_A'],s['min_over_B']]
          for name,pair in window.items() for gap in ['1','3','5','10'] for kind,r in pair[gap].items()
          for method,s in r['policies'].items()])
    crop=public['crop']
    fields=list(crop['same_frame']['A'])
    save('detection.csv',['reference','method',*fields],
         [[r,k,*[m[a] for a in fields]] for r in ['same_frame','archived'] for k,m in crop[r].items()])
    totals=public['epfl_crop']['totals']
    keys=list(totals['full'])
    extra={k:v['all'] for k,v in public['complement']['epfl'].items()}
    save('public-vehicles.csv',['method',*keys,'extra','extra_distinct_annotations'],
          [[k,*[v[f] for f in keys],extra.get(k,{}).get('extra'),
            extra.get(k,{}).get('distinct_recovered_annotations')] for k,v in totals.items()])
    data=dict(primary=field['primary']['directions'],windows=window,crop=crop,audit=public['crop_audit'],
              field_detail=public['complement']['field']['by_prior'],car=totals,extra=extra,
              ids=public['identity']['summary'],activity=public['trigger'])
    template=(HERE/'dashboard.html').read_text(encoding='utf-8-sig')
    assert template.count('__AGGREGATE__')==1
    html=template.replace('__AGGREGATE__',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    if re.search(r'<(?:img|video|audio|iframe|canvas|object)\b|https?://|data:image|fetch\s*\(',html,re.I):
        raise ValueError('Dashboard must never open any other asset')
    (REPORT/'index.html').write_text(html,encoding='utf8')
    print('Dashboard and',len(public),'aggregate files prepared.')


if __name__=='__main__':publish()
