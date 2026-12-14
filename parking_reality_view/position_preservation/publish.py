"""Build the aggregate-only report and spreadsheet-friendly tables from sealed inputs."""
import csv
import json
from pathlib import Path
from project import HERE, LAB, REPORT, digest, read_json, write_json

INCLUDE = ['metrics','diagnostics','scale','peers','recount']


def export(file, rows):
    keys = list(dict.fromkeys(name for row in rows for name in row))
    assert all(not isinstance(v,(list,tuple,dict)) for r in rows for v in r.values())
    with (REPORT/(file+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        out = csv.DictWriter(f, keys, lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def photo_rows(groups, test):
    return [dict(input=test, scope=where, method=name,
                 **{k:v for k,v in p.items() if k!='positions'}, **p.get('positions',{}))
            for where,scope in groups.items() for name,p in scope.items()]


def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    if not __debug__:
        raise ValueError('Assertions required')
    values = {k:read_json(LAB/(k+'.json')) for k in INCLUDE}
    s,g,a,e,v = (values[k] for k in INCLUDE)
    assert s['seal']==g['seal']==a['parent_seal']==e['reference']
    assert v['stamps']=={k:digest(LAB/(k+'.json')) for k in INCLUDE[:-1]}
    for k,r in values.items():
        text = json.dumps(r, ensure_ascii=False, allow_nan=False)
        assert all(s not in text.lower() for s in ('users/', 'users\\\\','file:', 'coordinates":', '.jpg', '-local.json'))
        write_json(REPORT/(k+'.json'),r)
        assert digest(REPORT/(k+'.json'))==digest(LAB/(k+'.json'))
    export('photos',photo_rows(s['totals'],'native')+photo_rows(a['totals'],'paired_360'))
    export('groups',photo_rows(s['groups'],'native')+photo_rows(a['groups'],'paired_360'))
    rows = []
    for m, cases in s['occupancy'].items():
        for rule,part in cases.items():
            row=dict(method=m,rule=rule,added=part['added'],different_photo_places=part['different_photo_places'])
            for cat in ('account','mapped','raw','changes'):
                row.update({cat+'_'+k:v for k,v in part[cat].items()})
            rows.append(row)
    export('occupancy',rows)
    rows = []
    for side,report in e['sides'].items():
        pairs = report['pairs']
        row = dict(rule=side,car_matches=report['car_refs'].get('found',0),
              car_outside=report['car_refs'].get('outside',0),car_unmatched=report['car_refs'].get('no_match',0),
              new_distinct=report['distinct_groups']['distinct_inputs'],max_reuses=report['distinct_groups']['max_reuses'],
              pairs=pairs['count'],same_label=pairs['general'].get('same',0),
              different_label=pairs['general'].get('different',0),unknown_label=pairs['general'].get('unverified',0))
        for name in ('joined_reference','formed_new','unmapped','newly_covered','already_seen',
                     'repeat_within_additions','now_mapped','multiple_codes','free'):
            row[name]=report['new_groups'].get(name,0)
        rows.append(row)
    export('peers',rows)
    export('equal', [dict(input=sz,scope=key,**stats)
          for sz,source in [('native',g),('paired_360',a)] for key,stats in source['comparable'].items()])
    page = (HERE/'page.html').read_text('utf8')
    assert page.count('@@METRICS@@')==1
    raw = json.dumps(values,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    (REPORT/'index.html').write_text(page.replace('@@METRICS@@',raw),encoding='utf8',newline='\n')
    print('Published five sealed summaries on disk, no photo records.')


if __name__=='__main__':
    main()
