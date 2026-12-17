"""Offline numerical and release checks for a downloaded checkout. Python 3.11+, stdlib only."""
import argparse
import csv
import json
import math
import hashlib
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'reports'/'parking-detector'
ORIGINAL=('A','B','B_NMS','C','C960','D','E','F')
ALL=(*ORIGINAL,'G','H','I')


def load(name):
    return json.loads((OUT/(name+'.json')).read_bytes())


def equal(x,y):
    assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-10),(x,y)


def stat(d,base=None):
    n=d['n']
    equal(d['absolute']/n,d['mae'])
    assert d['under']+d['over']+d['exact']==n
    assert d['displayed']-d['reference']==d['signed']
    assert abs(d['signed'])<=d['absolute'] and d['exact']<=d['within_one']<=n
    assert d['max_abs']+1e-10>=d['rmse']>=d['mae']-1e-10
    if 'better' in d:assert d['better']+d['worse']+d['same']==n
    if 'tp' not in d:return
    tp=d['tp']
    assert tp+d['fn']==d['reference'] and tp+d['fp']==d['displayed']
    assert 0<=d['repeat']<=d['fp'] and 0<=d['tp75']<=tp
    assert tp==sum(d[s+'_tp'] for s in ('small','medium','large'))
    assert d['reference']==sum(d[s+'_n'] for s in ('small','medium','large'))
    assert d['exact']==d['joint']+d['count_only']
    if d['displayed']:equal(d['precision'],tp/d['displayed'])
    if d['reference']:equal(d['recall'],tp/d['reference'])
    equal(d['f1'],2*tp/(d['reference']+d['displayed']))
    equal(d['f1_75'],2*d['tp75']/(d['reference']+d['displayed']))
    if base:
        assert d['reference']==base['reference'] and n==base['n']
        assert tp==base['tp']+d['gained']-d['lost']
        assert d['joint']==base['joint']+d['gained_joint']-d['lost_joint']


def csv_verify(name,source):
    with (OUT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    ids=set()
    for row in rows:
        key=row['scope'],row['method']
        assert key not in ids
        ids.add(key)
        d=source[key[0]][key[1]]
        for k,v in d.items():
            if v is None:assert not row[k]
            else:equal(float(row[k]),v)
    assert len(rows)==sum(map(len,source.values()))


def research_criteria(z,m):
    test={}
    robust={}
    keep={}
    for name in ('cnr','ndis'):
        a,b=z[name]['A'],z[name][m]
        test[name+'_mae']=b['absolute']*10<=9*a['absolute']
        test[name+'_f1']=b['f1']>a['f1']
        test[name+'_precision']=a['precision']-b['precision']<=.02
        keep[name+'_small']=b['small_tp']>a['small_tp']
        keep[name+'_large']=a['large_recall']-b['large_recall']<=.02
    test['small_recall']=sum(z[d][m]['small_tp']-z[d]['A']['small_tp'] for d in ('cnr','ndis'))>0
    test['blind_minus_loss']=z['ndis'][m]['blind_recovered']>z['ndis'][m]['lost']
    for d in ('epfl','pk_camera'):
        a,b=z[d]['A'],z[d][m]
        robust[d+'_mae']=20*b['absolute']<=21*a['absolute']
        robust[d+'_f1']=a['f1']-b['f1']<=.01
    return test,robust,keep


MANIFEST = OUT / 'sha256sums.txt'
ASSETS = {
    'md': 'README journal validation',
    'png': 'blind domain positions site speed temporal triple',
    'csv': 'camera-counts compute positions scale-site scale-triples scale temporal triples',
    'json': ('checks compute conditions coverage diagnostic metrics provenance public-groups '
             'quality scale screen sensitivity temporal-diagnostics temporal'),
    'mp4': 'comparison',
    'html': 'index',
}


def check_files():
    expected = {f'{name}.{ext}' for ext, stems in ASSETS.items() for name in stems.split()}
    actual = {f.name for f in OUT.iterdir() if f != MANIFEST}
    assert actual == expected, ('missing', expected - actual, 'unexpected', actual - expected)
    for f in OUT.iterdir():
        assert not f.is_symlink() and f.is_file(), f
    return sorted(expected)


def check_manifest(files, write):
    # The report directory is byte-preserving even with core.autocrlf=true.
    listing = ''.join(f'{hashlib.sha256((OUT / f).read_bytes()).hexdigest()}  {f}\n'
                      for f in files).encode('utf8')
    if write:
        MANIFEST.write_bytes(listing)
    assert MANIFEST.read_bytes() == listing, 'Report bytes or checksum manifest changed'


def check(write=False):
    if not __debug__:raise RuntimeError('Run without -O')
    files = check_files()
    a,b,diag,tmp=map(load,['metrics','scale','diagnostic','temporal'])
    independent=load('checks')
    coverage=load('coverage')
    conditions=load('conditions')
    history=load('temporal-diagnostics')
    assert history['seal']==tmp['seal']
    assert set(tmp['results'])=={'A','B_NMS','I'}
    assert conditions['observations']==coverage['observation_sha']==b['observations']
    assert a['observation_sha256']==independent['parent']==b['parent']
    assert b['observations']==diag['secondary_sha']==tmp['parent']
    assert set(a['gates']['by_method'])==set(ORIGINAL)-{'A','B_NMS'}
    assert set(b['gates'])==set('GHI')
    public={k:{**v,**b['public'][k]} for k,v in a['public'].items()}
    csv_verify('positions',a['public'])
    csv_verify('scale',{**b['public'],**{'visdrone_'+k:v for k,v in b['aerial']['scores'].items()}})
    for dataset,arms in public.items():
        assert b['public'][dataset]['A']==a['public'][dataset]['A']
        for m,d in arms.items():
            stat(d,arms['A'])
            if m in ORIGINAL and dataset in independent['matched'][m]:
                assert all(v==d[k] for k,v in independent['matched'][m][dataset].items())
    for arms in b['aerial']['scores'].values():
        for d in arms.values():
            stat(d,arms['A'])
            assert d['n']==548
    for m,d in {**a['gates']['by_method'],**b['gates']}.items():
        test,robust,keep=research_criteria(public,m)
        assert d['checks']==test and d['robustness']==robust
        assert d['detection']==all(test.values()) and d['portable']==all(robust.values())
        if m in b['gates']:
            assert d['retention']==keep and d['preserves_scale']==all(keep.values())
    three={**a['cnr_three']['results'],**b['cnr_three']}
    for m in ALL:
        f=b['site']['results'][m]
        z=f['pooled']
        stat(z)
        days=conditions['totals']
        for key in ('absolute','n','tp','fp','fn','joint','reference','exact'):
            assert sum(days[k][m][key] for k in ('day','night'))==public['ndis'][m][key]
            assert sum(days[k][m][key] for k in ('epfl_positive','epfl_without_positive'))==public['epfl'][m][key]
        assert z['n']==372 and z['transitions']['n']==369
        for k in ('n','signed','absolute','exact','displayed','reference','within_one'):
            assert sum(d[k] for d in f['cameras'])==z[k]==sum(d[k] for d in f['time_quarters'])
        assert sum(f['absolute_saving_by_camera'])==b['site']['results']['A']['pooled']['absolute']-z['absolute']
        assert z['transitions']['unchanged']==338 and f['positions']['OCCUPIED']==45
        details=diag['site'][m]
        equal(z['rmse']**2,details['bias_squared']+details['residual_variance'])
        if m in ORIGINAL:assert z==a['site']['counts']['all'][m]['pooled']
        g=three[m]
        stat(g['mapped'])
        stat(g['raw'])
        assert g['mapped']['n']==g['raw']['n']==4571
        q=g['account']
        assert g['mapped']['signed']==q['remaining_duplicates']+q['seen_on_free']-q['missed_occupied']-q['collapsed_different']
        # wrong_at_exact in clock_geometry refers to the *raw* total, before masking unknown groups.
        assert q['exact_locations']<=g['mapped']['exact']
        jointly_exact_raw=g['raw']['exact']-q['wrong_at_exact']
        assert 0<=jointly_exact_raw<=q['exact_locations']
        c=coverage['results'][m]['scopes']
        assert c['all']['both_raw_and_location']==jointly_exact_raw
        for k in ('n','raw_absolute','mapped_absolute','location_joint','raw_exact','both_raw_and_location'):
            assert c['all'][k]==c['same_minute'][k]+c['different_minute'][k]
            assert c['all'][k]==c['occupied'].get(k,0)+c['empty'].get(k,0)
        assert g['raw']['displayed']==q['known_count']+q['unknown_only']
        assert q['exact_locations']==three['A']['account']['exact_locations']+g['joint_won']-g['joint_lost']
    d=diag['missed_in_all']['all']
    assert d['n']==667==d['any_found']+d['missed']
    assert d['missed']==sum(d[k] for k in ('assignment_conflict','no_nearby_output','overlap_below_half'))
    for ds,group in diag['scale'].items():
        for m,sets in group.items():
            x=sets['all']
            assert x['new']==public[ds][m]['gained'] and x['lost']==public[ds][m]['lost']
    for m,test in tmp['results'].items():
        assert tmp['costs']['site'][m]['check']['baseline_panels']==498
        assert tmp['costs']['epfl'][m]['check']['baseline_panels']==726
        for s in ('S','U','W'):
            for k in ('epfl','epfl_file'):stat(test['public'][k][s],test['public'][k]['S'])
            f=test['site'][s]
            stat(f['grid'])
            audit=history['site'][m+'_'+s]
            assert sum(audit['absolute_quarters'])==f['grid']['absolute']
            assert audit['delta_absolute']==audit['changed_abs']+audit['unchanged_abs']
            equal(audit['delta_absolute']/f['grid']['transitions']['n'],f['grid']['delta_mae'])
            for key in ('tp','lost','gained'):
                assert sum(part[s][key] for part in history['epfl'][m].values())==test['public']['epfl'][s][key]
            assert f['stream']['n_transitions']==7380 and f['stream']['total_panel_observations']==7383
            if s=='S':
                assert f['grid']['absolute']==b['site']['results'][m]['pooled']['absolute']
                assert test['public']['epfl'][s]['tp']==public['epfl'][m]['tp']
            else:assert test['gates'][s]['all']==all(test['gates'][s]['checks'].values())
    html=(OUT/'index.html').read_text('utf8')
    payload=json.loads(html.split('id="aggregates" type="application/json">')[1].split('</script>')[0])
    assert payload['metrics']['public']==a['public'] and payload['scale']['site']==b['site']
    assert payload['temporal']['results']==tmp['results']
    assert payload['coverage']==coverage['results']
    assert 'connect-src \'none\'' in html and 'src="http' not in html and '@@METRICS@@' not in html
    for name in files:
        file=OUT/name
        if file.suffix in {'.json','.csv','.md','.html'}:
            txt=file.read_text(encoding='utf-8-sig')
            assert not re.search(r'([a-z]:[\\/]+Users|\.mp4\.part|\.sqlite|file:///|"xyxy"|"by_camera_xyxy")',txt,re.I),file
    for f in (HERE/'README.md',*OUT.glob('*.md')):
        for url in re.findall(r'\]\(([^)#\s]+)',f.read_text('utf8')):
            if not url.startswith(('https://','http://')):
                target=(f.parent/url).resolve()
                assert target.is_relative_to(HERE.parent), (f.name,url)
                if write and target==MANIFEST:continue
                assert target.is_file(),(f.name,url)
    provenance=load('provenance')
    for group in (history['code'],provenance['map'],provenance['split']['code'],
                  *provenance['scoring'].values(),provenance['export'],conditions['code'],coverage['code'],b['score_code'],diag['code'],tmp['code'],b['seal']['bindings']['code'],tmp['costs']['site']['A']['code']):
        for f,expected in group.items():
            path=(HERE/f).resolve()
            assert path.is_relative_to(HERE.parent),f
            assert hashlib.sha256(path.read_text('utf8').encode()).hexdigest()==expected,f
    screen=load('screen')
    assert screen['network_requests']==screen['errors']==0 and screen['tabs']==7
    assert int(screen['video']['nb_frames'])==int(float(screen['video']['duration'])*12)
    check_manifest(files, write)
    print(f'OK: {len(files)} report files and SHA-256 manifest')
    print('OK: 11 detectors, 9 public scopes, two aerial scopes, 3 panel cameras, 4571 triples, temporal controls and offline report')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true',help='Publisher only: regenerate checksums after review')
    check(parser.parse_args().write)
