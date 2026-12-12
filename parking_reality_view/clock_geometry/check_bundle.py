"""Read-only checks on the public artifacts; stdlib only. No site cache required."""
import csv
import json
import math
from pathlib import Path
import re
import struct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'reports'/'clock-geometry'


def metric(name):
    def fail(x):
        raise ValueError('Non-finite value '+x)
    return json.loads((ROOT/'metrics'/(name+'.json')).read_text(encoding='utf8'),parse_constant=fail)


def table(name):
    with (ROOT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def run():
    if not __debug__:raise ValueError('Run without -O')
    all_files=[p for p in ROOT.rglob('*') if p.is_file()]
    for f in all_files:
        assert not re.search(r'private|local|\.partial|\.np[yz]|\.jsonl|\.sqlite',f.name)
        assert f.suffix in {'.csv','.json','.html','.md','.png','.mp4'}
    for f in (ROOT/'metrics').glob('*.json'):metric(f.stem)
    for f in list(ROOT.glob('*.md'))+list(HERE.glob('*.md')):
        for path in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf8')):
            if not path.startswith('https://'):
                where=(f.parent/path).resolve()
                assert where.is_relative_to(HERE.parent) and where.exists(),(f,path)
    data=json.loads((ROOT/'metrics.json').read_bytes())
    doc=(ROOT/'index.html').read_text(encoding='utf8')
    cached=json.JSONDecoder().raw_decode(doc.split('const data=',1)[1])[0]
    assert cached==data and 'https://' not in doc
    pri=metric('three')
    assert pri['seal']==metric('three-seal')['sealed']
    assert metric('assist')['seal']==metric('assist-seal')['output']
    assert metric('consensus')['prediction_hash']==metric('consensus-seal')['output']
    assert metric('order')['stamp']==metric('order-seal')['output']
    x=pri['counts']['all']['results']
    assert sum(r['n'] for r in data['series'])==pri['counts']['scored']
    for v in table('comparison'):
        k=v['method']
        src=metric('consensus')['count'] if k=='consensus' else (
             metric('parking')['triplets']['all']['results']['guarded'] if k=='nine' else x[k])
        assert src==data['predictions'][k]
        for name in ['n','mae','rmse','exact','bias','mean_reference','mean_prediction']:
            assert math.isclose(src[name],float(v[name]))
        assert int(v['exact_sets'])==round(src['n']*src['exact'])
        assert math.isclose(src['exact']+src['over']+src['under'],1.)
    assert len(table('comparison'))==len(data['predictions'])
    for name in ['guarded','local']:
        assert math.isclose(sum(float(q[name])*int(q['n']) for q in table('by-day'))/x[name]['n'],x[name]['mae'])
        assert math.isclose(sum(float(q[name])*int(q['samples']) for q in table('triples'))/x[name]['n'],x[name]['mae'])
    assert len(table('field'))==6 and len(table('order'))==6
    assert len(table('other-views'))==len(metric('assist')['scores'])
    assert len(table('controls'))==10 and len(table('input'))==3
    for rec in data['locations'].values():
        assert rec['same']+rec['different']+rec['unverified']==rec['proposals']
    t=data['totals']
    assert t['total']-t['truth']==(t['unknown_only']+t['remaining_duplicates']+t['seen_on_free']-
                                    t['missed_occupied']-t['collapsed_different'])
    assert (t['correct_collapse']+t['collapsed_different']+t['unverified_collapse'])==x['guarded']['reductions']
    assert data['site_facility_count'] is None and data['common_metric_position'] is None
    assert sum(a['pair_pass'] for a in data['field'])==2*data['qualified']
    a=metric('assist')
    assert sum(v.get('free',0) for v in a['source_gap_minutes'].values())==a['scores']['all']['counts']['extra_free']
    assert a['added']['targets']==pri['counts']['scored']*3
    assert sum(data['order']['count_span'].values())==data['proposed']
    assert len(list(ROOT.glob('*.png')))==metric('screen')['tabs']
    for f in ROOT.glob('*.png'):
        assert list(struct.unpack('>II',f.read_bytes()[16:24]))==metric('screen')['screen']
    assert metric('screen')['nonlocal_requests']==0 and metric('screen')['errors']==0
    assert (ROOT/'comparison.mp4').read_bytes()[4:8]==b'ftyp'
    print('Aggregate report validated:',len(all_files),'files,',len(data['predictions']),
          'count comparisons,',x['guarded']['n'],'scored bundles. No source inputs used.')


if __name__=='__main__':run()
