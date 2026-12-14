"""Only aggregated statistics can reach the report directory."""
import csv
import json

from inputs import CODE, REPORT, ROOT, digest, read_json, write_json

def table(name, columns):
    fields = list(dict.fromkeys(k for row in columns for k in row))
    with (REPORT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(columns)


def lines(data, section):
    return [dict(split=k, method=mode, **v)
            for k,d in data.items() for mode,v in d[section].items()]


def publish():
    source = read_json(ROOT/'metrics.json')
    diag = read_json(ROOT/'diagnostic.json')
    if not (source['seal_sha256'] == diag['original_seal'] == digest(ROOT/'seal.json')):
        raise ValueError('Detached study')
    REPORT.mkdir(parents=True, exist_ok=True)
    metrics = source['splits']
    for section in ('counts', 'locations', 'identities', 'comparison'):
        table(section,lines(metrics,section))
    table('registrations',[dict(split=k,**d['registration']) for k,d in metrics.items()])
    table('known_geometry',[dict(split=k,method=m,**d['counts'][m],
        position_f1=d['locations'].get(m,{}).get('f1'),
        wrong_pairs=d['identities'].get(m,{}).get('wrong_pairs'))
        for k,d in diag['exact_registration'].items() for m in ('fullbox','common')])
    table('groups',[dict(group=g,n=v['n'],annotated=v['labeled'],
        **{'mae_'+k:a for k,a in v['mae'].items()},
        **{'f1_'+k:a for k,a in v['f1'].items()},
        wrong_pairs_common=v['wrong_pairs']) for g,v in diag['prefixes'].items()])
    write_json(REPORT/'metrics.json', source)
    write_json(REPORT/'diagnostic.json',diag)

    extra = read_json(ROOT/'failures.json')
    write_json(REPORT/'failures.json', extra)
    write_json(REPORT/'audit.json', read_json(ROOT/'audit.json'))
    table('visibility', [dict(group=k,**v) for k,v in extra['object_outcomes'].items()])
    browser = dict(splits=metrics, known=diag['exact_registration'], post=extra, cameras=diag['prefixes'])
    template = (CODE/'page.html').read_text('utf8')
    if template.count('@@METRICS@@') != 1:
        raise ValueError('Template')
    safe = json.dumps(browser, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False).replace('<', r'\u003c')
    flat = template.replace('@@METRICS@@', safe)
    (REPORT/'index.html').write_text(flat, 'utf8', newline='\n')


if __name__ == '__main__':
    publish()
