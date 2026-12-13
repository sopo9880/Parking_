"""Local public-only consistency and arithmetic verification. No pip packages or video needed."""
import csv
from math import isclose,sqrt
import struct
import re
from storage import PUBLIC as R,SRC,code,read
from make_page import render

METHODS=('base','bottom_plane','bottom_local','center_plane','center_local')
INPUTS=('ordinary','steady','eight','reduced')


def validate(err):
    n=err['n']
    assert err['exact']+err['over']+err['under']==n
    assert err['exact']<=err['within_one']<=n
    assert isclose(err['absolute_sum']/n,err['mae'])
    assert isclose(sqrt(err['mse_sum']/n),err['rmse'])
    assert abs(err['bias'])<=err['mae']+1.e-10
    assert err['mae']<=err['rmse']+1.e-10
    if 'increase' in err:
        assert n-1==sum(err[k]['n'] for k in ('increase','decrease','steady'))


def table(name):
    with (R/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def position_checks(t):
    z=t['counts']['scores']
    checks=t['verification']
    assert checks['total_scored']==sum(w['all']['total']['n'] for x in z.values() for w in x.values())
    assert checks['program']==code('verify_layout.py')
    assert t['counts']['program']==code('count_score.py')
    rows=table('comparison')
    assert len(rows)==len(set((v['inputs'],v['method']) for v in rows))==len(METHODS)*len(INPUTS)
    for r in rows:
        case,m=r['inputs'],r['method']
        q=z[case][m]
        assert t[case+'-seal']['all_original_results_equal']
        assert t[case+'-seal']['sealed']==t['counts']['locked'][case]
        orig=z[case]['base']
        for i in ('positions','previously_unlinked','per_triple_additions','active_new','strict_new'):
            n=q[i]
            assert n['same']+n['different']+n['unverified']==n['distinct']<=n['repeated']
        for label in ['same','different','unverified']:
            assert orig['positions'][label]+q['previously_unlinked'][label]==q['positions'][label]
        section=checks['checks'][case][m]
        comp=section['components']
        for k in ['all','same_minute']:
            v=q[k]
            for u in ('total','labeled'):
                validate(v[u])
            a=v['changes']
            assert sum(a[x] for x in ('better','worse','even'))==v['total']['n']
            assert a['correct_collapse']+a['unverified_collapse']+a['collapsed_different']==a['reduction']
            assert a['affected']>=a['better']+a['worse']
        v=q['all']
        assert sum(section['day_totals'])==sum(section['gap_minutes'])==sum(section['unrepeated_support'].values())
        assert sum(section['day_totals'])==section['unrepeated_picture_location_pairs']
        assert sum(section['same_minute_unrepeated'].values())==section['gap_minutes'][0]
        assert section['active_edges']==q['active_new']['repeated']
        assert len(q['day_effects'])==8
        assert sum(a['absolute_sum'] for a in q['day_effects'])==v['total']['absolute_sum']
        assert comp['exact_and_correct']+comp['cancellation']==v['total']['exact']
        assert comp['matched_set']==v['changes']['exact_locations']
        signed=comp['duplicates']+comp['free']-comp['missed']-comp['false_fusions']
        assert abs(signed-v['labeled']['n']*v['labeled']['bias'])<1.e-6
        assert abs(signed+comp['unpaired']-v['total']['n']*v['total']['bias'])<1.e-6
        for a,b in [('all','total'),('referenced','labeled')]:
            assert float(r[a+'_mae'])==v[b]['mae'] and float(r[a+'_rmse'])==v[b]['rmse']
            assert int(r[a+'_count_exact'])==v[b]['exact']
        assert int(r['same'])==q['positions']['same']
        assert int(r['new_same'])==q['previously_unlinked']['same']
        assert int(r['distinct_photo_position_pairs'])==section['unrepeated_picture_location_pairs']
    p=t['paired-boxes']['links']['additional']
    h=checks['checks']['ordinary']['bottom_plane']
    assert p['by_type']['all']['n']==h['unrepeated_picture_location_pairs']
    assert p['repeated']==h['active_edges']
    assert t['probe']['matches']==t['probe']['snapshots'] and t['probe']['jsonl_cli_verified']
    assert t['probe']['extra_collapses']==z['steady']['bottom_plane']['all']['changes']['reduction']
    assert t['probe']['field_unique_count'] is None


def projection_checks(t):
    tests=t['result']
    assert tests['gate']['pass_all']==(tests['gate']['no_disjoint_errors'] and
                    all(all(v.values()) for v in tests['gate']['scenes'].values()))
    assert t['views']['file_sha256']==t['layout-seal']['source']
    assert tests['sealed']==t['layout-seal']['outputs']==t['diagnosis']['source']
    rows=table('simulated')
    assert len(rows)==len(tests['static'])+sum(len(d) for d in tests['dynamic'].values())
    for r in rows:
        scenario=r['scenario']
        z=tests['static'] if scenario=='static' else tests['dynamic'][scenario]
        x=z[r['condition']]
        a=x['counts']
        assert a['linked_pairs']==a['same_id']+a['wrong_id']
        assert a['pair_opportunities']==a['missing_pairs']+a['same_id']
        assert a['joined']-a['visible']==a['missed_reductions']-a['incorrect_reductions']
        assert int(r['n'])==x['baseline']['n']
        assert float(r['grouped_mae'])==x['grouped']['mae']
        assert int(r['same_id'])==a['same_id']
        for k in ('grouped','baseline'):
            validate(x[k])
    assert tests['static']['disjoint']['counts']['linked_pairs']==0
    assert not tests['gate']['pass_all']
    rows=table('proxy')
    assert len(rows)==20 and t['offsets']['evaluation_only']
    for r in rows:
        v=t['offsets']['values'][r['proxy']][r['condition']]
        assert int(r['same_id'])==v['counts']['recovered']
        assert int(r['opportunities'])==v['counts']['possible']
        assert float(r['median_meters_simulated'])==v['virtual_error_m']['p50']


def field_checks(t):
    assert t['field-change']['sealed']==t['field-control']['sealed']
    assert t['field-control']['program']==code('field_control.py')
    result=t['field-control']['within']
    for half in [0,1]:
        q=result['pooled']['halves'][half]
        for k in q:
            assert q[k]==sum(v['halves'][half][k] for v in result['camera'].values())
        assert q['total']==q['both']+q['one']+q['neither']
        assert q['other_supported']+q['correct_supported']==q['supported']
    records=table('field')
    assert len(records)==9
    for row in records:
        z=t['field-change']['controls'][row['sampling']]
        p=z['pairs'][row['view_pair']]
        u,v=row['view_pair'].split('-')
        assert p['comparisons']==int(row['location_combinations'])==(
            z['views'][u]['entire']['anchors']*z['views'][v]['entire']['anchors'])
        assert z['summary']['screened']==sum(i['comparisons'] for i in z['pairs'].values())
        assert int(row['supported_both'])==p['repeated']<=min(m['passed'] for m in p['halves'])
        g=t['field-control']['between'][row['sampling']]['pairs'][row['view_pair']]
        assert g['scores']['maximum']==float(row['strongest_reversal'])
    assert t['field-change']['site_total'] is None and t['field-change']['identity_verified'] is None
    assert t['real-result']['scope_unique'] is None


def files(data):
    assert (R/'index.html').read_text(encoding='utf8')==render(data)
    names='overview control projection counts support'.split()
    for file in names:
        z=(R/(file+'.png')).read_bytes()
        assert z[:8]==b'\x89PNG\r\n\x1a\n' and struct.unpack('>II',z[16:24])==(1440,900)
    movie=(R/'comparison.mp4').read_bytes()
    assert movie[4:8]==b'ftyp' and movie.index(b'moov')<movie.index(b'mdat')
    report=read(R/'screen.json')
    assert report['errors']==report['network_requests']==0 and int(report['video']['nb_frames'])==480
    for p in [*R.glob('*.md'),*SRC.glob('*.md')]:
        refs=re.findall(r'\]\(([^ )]+)\)',p.read_text(encoding='utf-8'))
        for link in refs:
            if link.startswith(('http:', 'https:', '#')):continue
            assert (p.parent/link.split('#')[0]).exists(),(p.name,link)
    names=set(s+'.png' for s in names)
    names.update(('index.html','screen.json','metrics.json','comparison.csv','field.csv','simulated.csv',
                  'proxy.csv','README.md','validation.md','comparison.mp4'))
    assert names=={p.name for p in R.iterdir()}
    for p in [*R.glob('*.json'),*R.glob('*.html'),*R.glob('*.csv')]:
        raw=p.read_text(encoding='utf-8-sig').lower()
        assert not any(s in raw for s in ('c:\\', 'c:/users', 'appdata','/users/', '.mp4','data:image/',
                 'by_camera_xyxy','coordinates_private','image_id','slot_id','trajectory','fetch(')),p.name


def run():
    t=read(R/'metrics.json')
    d=t['definitions']
    assert not any(d[k] for k in ('production','new_training','operator_setup','image_pixels_exported'))
    assert d['site_unique_count'] is None
    position_checks(t)
    projection_checks(t)
    field_checks(t)
    files(t)
    print(f"OK: aggregate arithmetic for {t['verification']['total_scored']:,} scored estimates, projection controls, field summaries, links and files.")


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
