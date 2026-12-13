"""Check the aggregate report in an offline checkout. Standard library only.

Never reads source media, labels, user profile data, inference caches or SQLite.
Checks internal consistency, not the truth of an observation.
"""
from hashlib import sha256
from pathlib import Path
import csv
import json
import math
import re
import struct
import tempfile
from unittest.mock import patch
from urllib.parse import unquote

import publish
from frozen import HERE, REPORT, NAMES, read

IMAGES = ('overview', 'changes', 'overlap', 'locations', 'peers', 'verify')


def check_code(path, recorded):
    # Original shebang-free source files on the research PC were written with
    # LF, CRLF or LF plus a final CRLF. Git normalizes all three to LF blobs.
    lf = path.read_bytes().replace(b'\r\n', b'\n')
    formats = [lf, lf.replace(b'\n', b'\r\n')]
    if lf.endswith(b'\n'):
        formats.append(lf[:-1]+b'\r\n')
    assert recorded in {sha256(buf).hexdigest() for buf in formats}, path.name


def check_sources(r):
    files = {
        'anchors-seal': 'anchors', 'exact-seal': 'exact', 'points': 'points',
        'stability': 'stability', 'public': 'public', 'coverage': 'patch_loss',
        'peer': 'peer', 'support-seal': 'support', 'support': 'support_score',
    }
    for name, mod in files.items():
        check_code(HERE/(mod+'.py'), r[name]['program'])
    for name, mod in [('inputs', 'frozen'), ('witness-seal', 'witness')]:
        check_code(HERE/(mod+'.py'), r[name]['code'])
    check_code(HERE.parent/'clock_geometry'/'parking_infer.py', r['anchors-seal']['fitter'])
    assert r['inputs']['field_inputs'] == r['anchors-seal']['input']
    assert r['anchors-seal']['sealed'] == r['exact-seal']['parent'] == r['playback']['inputs']
    assert r['exact-seal']['sealed'] == r['points']['input']
    assert r['anchors-seal']['weights'] == r['exact-seal']['sha_weights']
    assert r['witness-seal']['inputs'] == r['inputs']['counts'] == r['history']['sha_counts']
    assert r['witness-seal']['sealed'] == r['repeatability']['input_hash']
    assert r['inputs']['public'] == r['public']['locked']
    assert r['support-seal']['proposals'] == r['peer']['seal']
    assert r['support-seal']['sealed'] == r['support']['locked']


def count_metrics(x):
    assert x['over'] + x['under'] + x['exact'] == x['n']
    assert x['exact'] <= x['within_one'] <= x['n']
    assert x['max_absolute'] + 1e-8 >= x['rmse'] >= x['mae'] - 1e-8
    assert abs(x['signed_mean']) <= x['mae'] + 1e-8
    for u in (x['mae'], x['signed_mean'], x['rmse']**2):
        assert math.isclose(u*x['n'], round(u*x['n']), abs_tol=1e-6)


def field(r):
    a, x, p = r['anchors-seal'], r['exact-seal'], r['points']
    v, rep = r['verification'], r['replay']
    assert not p['physical_verified'] and p['owner_precision'] is None
    assert rep['same_as_sealed'] and not rep['before_ready_positions_sent']
    assert a['init_n'] + a['online_n'] == rep['samples'] == v['replayed_frames'] == r['playback']['n']
    assert 3*rep['samples'] == rep['camera_observations_checked'] == r['playback']['checks']
    assert 3*a['online_n'] == rep['online_camera_assignments']
    assert x['requested'] == x['decoded'] == x['pts_matched'] == v['scheduled_frames']
    assert x['panels'] == 3*x['decoded'] and x['common'] == x['common_same_boxes']
    assert r['monitor-check']['source_frames'] == rep['samples']
    assert r['monitor-check']['errors'] == r['monitor-check']['external_requests'] == 0
    for view in NAMES:
        row = a['summary'][view]
        assert row['assigned'] + row['unassigned'] == row['raw']
        assert row['used_after_initialization'] <= row['locations']
    for key, mapping in p['map_only'].items():
        groups = list(mapping['panels'].values())
        assert sum(b['in_frame'] for b in groups) == p['in_image'] == v['cohort_positions']
        for k in ('paired', 'sole'):
            assert sum(b[k] for b in groups) == mapping[k]
        for c, q in mapping['panels'].items():
            assert q['anchors'] == a['summary'][c]['locations']
        table = p['associations'][key]
        for q in table.values():
            assert q['all_rows'] == q['occupied'] + q['empty'] + q['not_visible']
            assert q['direct'] == q['direct_only'] + q['direct_and_site']
            assert q['active_site'] == q['site_only'] + q['direct_and_site']
            assert q['occupied'] == q['neither'] + q['direct'] + q['site_only']
        for k in ('all_rows', 'occupied', 'not_visible', 'direct', 'active_site', 'neither'):
            assert table['all'][k] == table['online'][k] + table['before_300'][k]
    h = r['history']
    assert h['sample_count'] == r['inputs']['site_times'] == 124
    assert h['no_fit'] and r['inputs']['identical_2_5']
    for name in (*NAMES,'sum_against_panel_sum','sum_scope_difference'):
        panel = h['panel'][name]
        for label in ('all', 'after_initial'):
            count_metrics(panel[label])
    ch = h['changes']
    phases = [ch[k] for k in ('increase', 'decrease', 'unchanged')]
    assert sum(u['n'] for u in phases) == h['sample_count']-1
    for col in ('panels', 'detected'):
        for k, num in ch['all'][col].items():
            assert sum(row[col].get(k, 0) for row in phases) == num
        for row in phases:
            assert sum(row[col].values()) == row['n']
    for methods in p['post_init_definitions_not_equal'].values():
        for item in methods.values():
            count_metrics(item['measures'])
            assert sum(u['n'] for u in item['changes'].values()) + 1 == item['measures']['n']
    both = p['associations']['bottom20']['online']
    print('Location support on occupied references:', both['direct'], both['active_site'], 'of', both['occupied'])
    print('Signed magnitude hits:', sum(u['detected']['exact'] for u in phases[:2]),
          'false changes:', phases[2]['detected']['spurious_change'])


def cross_camera(r):
    data, s = r['public'], r['support']
    assert data['scored']['all']['n']+data['missing'] == data['inputs'] == r['inputs']['public_snapshots']
    for scenario in data['scored'].values():
        z = scenario['terms']
        assert z['official_view_occupancies'] == z['correct_view_occurrences']+z['missed_view_occurrences']
        assert z['one_view_occ'] + z['two_view_occ'] + z['three_view_occ'] == z['official_union']
        assert z['two_view_occ'] + 2*z['three_view_occ'] == z['excess']
        for method, score in scenario['scenarios'].items():
            count_metrics(score)
            assert score['n'] == scenario['n']
            if 'locations_and_multiplicity_correct' in score:
                assert score['locations_and_multiplicity_correct']+score['wrong_location_or_grouping_at_exact'] == score['exact']
    linked = r['peer']['scopes']['all']
    terms = data['scored']['all']['terms']
    assert linked['lost'] == terms['missed_view_occurrences']
    assert linked['same_and_positive'] <= terms['peer_covers_missing_view'] <= linked['lost']
    assert r['coverage']['counts']['distinct_images']['lost'] == r['coverage']['counts']['distinct_images']['classified_losses']
    assert r['verification']['replayed_public_suggestions'] == r['support-seal']['total']
    assert s['groups']['any']['before']['proposals'] + s['missing_triple_proposals'] == r['support-seal']['total']
    for part in ('groups', 'distinct', 'distinct_days', 'leave_one_day_out'):
        for block in s[part].values():
            for k in ('before', 'after'):
                q = block[k]
                assert q['proposals'] == q['occupied'] + q['free'] + q['unverified']
            for k in ('proposals', 'occupied', 'free', 'unverified'):
                assert block['before'][k] == sum(g[k] for g in block['by_evidence'].values())
                assert block['after'][k] == block['by_evidence']['aligned'][k]
    daily = s['days']
    main = s['groups']['not_later']
    for phase in ('before', 'after'):
        for k in ('proposals', 'occupied', 'free', 'unverified'):
            assert main[phase][k] == sum(d[phase][k] for d in daily)
    def improved(d):
        pre, post = d['before'], d['after']
        return bool(pre['occupied'] and post['occupied'] and
                    post['free']/post['occupied'] <= pre['free']/pre['occupied'])
    n = sum(improved(d) for d in daily)
    old, new = main['before'], main['after']
    assert n == s['gate']['nonworse_days'] and len(daily) == 8
    assert s['gate']['eligible_for_followup_only'] == (
        n >= 6 and new['occupied']*2 >= old['occupied'] and
        new['free']/new['occupied'] <= 0.75*old['free']/old['occupied'])
    print('Days meeting transfer condition:', n, 'of', len(daily), 'eligible:', s['gate']['eligible_for_followup_only'])


def check_files(records):
    assert set(p.stem for p in (REPORT/'metrics').iterdir()) == set(publish.TABLES) | {'screen'}
    for name, value in records.items():
        assert read(REPORT/'metrics'/(name+'.json')) == value
    page = (REPORT/'index.html').read_text(encoding='utf8')
    data = json.dumps(records, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    assert (HERE/'dashboard.html').read_text(encoding='utf8').replace('__DATA__', data) == page
    with tempfile.TemporaryDirectory() as tmp, patch.object(publish, 'REPORT', Path(tmp)):
        n = publish.write_table(records)
        def table(p):
            with p.open(encoding='utf-8-sig', newline='') as f:
                return list(csv.reader(f))
        actual = table(REPORT/'comparison.csv')
        assert table(Path(tmp)/'comparison.csv') == actual
        assert len(actual) == n+1 and all(len(row) == 6 for row in actual)
    for f in [*HERE.glob('*.md'), *REPORT.glob('*.md')]:
        for dest in re.findall(r'\]\(([^)]+)\)', f.read_text(encoding='utf8')):
            if dest.startswith('https://'):
                continue
            path = (f.parent/unquote(dest.split('#')[0])).resolve()
            assert path.is_relative_to(HERE.parents[1]) and path.exists(), (f.name,dest)
    screen = read(REPORT/'metrics'/'screen.json')
    assert screen['tabs'] == len(IMAGES) and not screen['errors'] and not screen['nonlocal_requests']
    for name in IMAGES:
        data = (REPORT/(name+'.png')).read_bytes()
        assert data.startswith(b'\x89PNG\r\n\x1a\n')
        assert list(struct.unpack('>II',data[16:24])) == screen['screen']
    with (REPORT/'comparison.mp4').open('rb') as f:
        assert f.read(8)[4:] == b'ftyp'
    assert int(screen['video']['nb_frames']) == 12*float(screen['video']['duration'])
    print('Verified aggregate files:', len(records), 'CSV rows:', n, 'screens:', len(IMAGES))


def main():
    if not __debug__:
        raise RuntimeError('Run without Python -O')
    m = read(REPORT/'metrics.json')
    assert not m['production'] and not m['operator_map_in_inference']
    assert m['unique_vehicle_accuracy'] is None and m['physical_xy_accuracy'] is None
    r = m['records']
    assert tuple(r) == publish.TABLES
    publish.validate(r)
    check_sources(r)
    field(r)
    cross_camera(r)
    check_files(r)


if __name__ == '__main__':
    main()
