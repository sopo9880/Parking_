"""Build only the selected non-identifying aggregate reports; do not walk private directories."""
import csv
import json
import re
from frozen import HERE, OUT, REPORT, NAMES, read, save

TABLES=('inputs','history','anchors-seal','witness-seal','exact-seal','points','stability',
        'repeatability','public','coverage','peer','support-seal','support','verification',
        'playback','monitor-check','replay')
PARENT='319483df85bcfbb4a405df975f2174a70c2c6d98'


def validate(value):
    if isinstance(value,str):
        if (len(value)>150 or re.search(r'[\\/]|[a-zA-Z]:|https?:|\.mp4|\.sqlite|\.jpg|\.png|\.jsonl|<|>',value)):
            raise ValueError('Local material is not publishable')
    if isinstance(value,list):
        if len(value)>8:raise ValueError('Unexpected array')
        for x in value:validate(x)
    if isinstance(value,dict):
        for k,v in value.items():
            if k in ('local','frame','boxes','rois','patch','active','observations_private','video_path',
                      'observation_time','xy','coordinates','endpoint_s','current','truth','pts','times','notes'):
                if k=='active' and isinstance(v,dict) and ('measures' in v or 'macro_support' in v):pass
                elif (k=='boxes' and isinstance(v,dict) and 'all' in v and
                      all(isinstance(t,dict) and 'panel_intervals' in t for t in v.values())):pass
                else:raise ValueError('Unexpected detail field '+str(k))
            validate(str(k))
            validate(v)


def build():
    records={}
    for name in TABLES:
        record=read(OUT/(name+'.json'))
        if name=='anchors-seal':record.pop('source')
        if name=='history':record.pop('sha_reference')
        validate(record)
        records[name]=record
    return dict(base_commit=PARENT,study='overlap-evidence',operator_map_in_inference=False,
                stage='exploratory_reused_development',production=False,
                unique_vehicle_accuracy=None,physical_xy_accuracy=None,records=records)


def write_table(d):
    def row(corpus,unit,scope,metric,value,n=None):
        if value is not None and type(value) in (int,float):
            table.append((corpus,unit,scope,metric,value,n))
    table=[]
    h=d['history']
    for k in (*NAMES,'sum_against_panel_sum','sum_scope_difference'):
        for phase in ('all','after_initial'):
            a=h['panel'][k][phase]
            for m,v in a.items():row('site','count',k+'_'+phase,m,v,a['n'])
    for k,items in h['changes'].items():
        for mode in ('panels','detected'):
            for m,v in items[mode].items():row('site','change',k+'_'+mode,m,v,items['n'])
    for k,v in h['collisions'].items():
        for m,u in v['unique'].items():row('site','collision',k,m,u,v['unique']['n'])
    for key,result in d['repeatability']['cadence'].items():
        for name in ('all','after_ten'):
            for kind,samples in result[name].items():
                for group,x in samples.items():
                    for m,v in x.items():row('site',key+'fps',name+'_'+kind+'_'+group,m,v,x['n'])
        for unit in ('boxes','intervals'):
            for label,b in result['witness'][unit].items():
                n=b['observations' if unit=='boxes' else 'n']
                for m,x in b.items():row('site',key+'fps_'+unit,label,m,x,n)
    for method,info in d['points']['map_only'].items():
        for k in ('paired','sole'):row('site','point',method,k,info[k],d['points']['in_image'])
        for sub,label in d['points']['associations'][method].items():
            for k,v in label.items():row('site','point_support',method+'_'+sub,k,v,label['all_rows'])
    for k,group in d['points']['post_init_definitions_not_equal'].items():
        for m,v in group.items():
            for l,num in v['measures'].items():row('site','definition_diagnostic',k+'_'+m,l,num,v['measures']['n'])
    for k,s in d['public']['scored'].items():
        for name,a in s['scenarios'].items():
            for m,v in a.items():row('cnr','official_location_union',k+'_'+name,m,v,s['n'])
        for key,n in s['terms'].items():row('cnr','memberships',k,key,n,s['n'])
    for k,t in d['coverage']['counts'].items():
        for name,count in t.items():row('cnr','position_errors',k,name,count)
    for k,v in d['peer']['scopes'].items():
        for name,n in v.items():row('cnr','other_views',k,name,n)
    for group in ('groups','distinct','distinct_days'):
        for k,p in d['support'][group].items():
            for q in ('before','after'):
                for name,v in p[q].items():row('cnr',group,str(k)+'_'+q,name,v,p[q]['proposals'])
    with (REPORT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('dataset','unit','subset','statistic','value','subset_size_when_applicable'))
        w.writerows(table)
    return len(table)


def run():
    bundle=build()
    REPORT.mkdir(parents=True,exist_ok=True)
    (REPORT/'metrics').mkdir(exist_ok=True)
    for n,content in bundle['records'].items():save(REPORT/'metrics'/(n+'.json'),content)
    save(REPORT/'metrics.json',bundle)
    n=write_table(bundle['records'])
    print('tables',len(TABLES),'summary CSV rows',n)
    html=(HERE/'dashboard.html').read_text('utf8')
    if html.count('__DATA__')!=1:raise ValueError('Missing dashboard data token')
    html=html.replace('__DATA__',json.dumps(bundle['records'],ensure_ascii=False,separators=(',',':'),allow_nan=False))
    (REPORT/'index.html').write_text(html,encoding='utf8')


if __name__=='__main__':run()
