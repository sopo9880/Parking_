"""Self-contained release check. No images, models, site information or GPU required."""
from pathlib import Path
import csv
import hashlib
import json
import math
import re

CODE = Path(__file__).resolve().parent
PUB = CODE.parent / 'reports' / 'vehicle-evidence'


def read(name):
    return json.loads((PUB/name).read_bytes())


def close(x, y):
    assert math.isclose(x, y, abs_tol=1e-10), (x, y)


def main():
    m = read('metrics.json')
    diag = read('diagnostic.json')
    assert diag['original_seal'] == m['seal_sha256'] == read('audit.json')['seal']
    for key, hashval in m['sources']['code'].items():
        assert hashlib.sha256((CODE/key).read_text('utf8').encode()).hexdigest() == hashval
    assert not m['decision']['production_change']
    splits = m['splits']
    checked, verified = 0, 0
    for scope, data in splits.items():
        geom = data['registration']
        assert 3*data['n'] == geom['attempted']
        assert geom['wrong'] <= geom['accepted'] <= geom['attempted']
        for name, d in data['counts'].items():
            assert d['n'] == data['n'] == d['under']+d['over']+d['exact']
            assert d['signed'] == d['displayed']-d['reference']
            close(d['signed']/d['n'], d['bias'])
            close(d['absolute']/d['n'], d['mae'])
            assert d['within_one'] >= d['exact']
            checked += 1
        for name, d in data['locations'].items():
            assert d['images'] == data['labeled']
            assert d['exact'] == d['joint']+d['count_only']
            assert d['tp']+d['fn'] == d['truth'] and d['tp']+d['fp'] == d['listed']
            close(d['f1'], 2*d['tp']/(d['truth']+d['listed']))
            for parts in (('small', 'medium', 'large'), ('edge', 'interior')):
                assert sum(d[p+'_tp'] for p in parts) == d['tp']
                assert sum(d[p+'_n'] for p in parts) == d['truth']
            verified += 1
        for name, d in data['identities'].items():
            assert d['displayed'] == data['locations'][name]['listed']
            assert d['displayed'] == (d['truth']-d['missed'] + d['duplicates_remaining']
                                       + d['unassigned_groups'] - d['collapsed'])
            assert d['merged_pairs'] == d['consistent_pairs']+d['wrong_pairs']+d['untested_pairs']
            assert d['available']+d['missed'] == d['truth']
    assert checked == 30 and verified == 24
    for name in splits['overall']['counts']:
        a = splits['overall']['counts'][name]
        for k in ('n', 'displayed', 'reference', 'absolute', 'exact', 'under', 'over'):
            assert a[k] == sum(splits[sp]['counts'][name][k] for sp in ('train','validation','test'))
    with (PUB/'counts.csv').open('r', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 30
        for row in rows:
            d = splits[row['split']]['counts'][row['method']]
            for k, v in d.items():
                close(float(row[k]), v)
    for path in PUB.iterdir():
        if path.suffix in ('.json', '.md', '.csv', '.html'):
            text = path.read_text('utf-8-sig')
            assert not re.search(r'(?i)[a-z]:[\\/]|/imgs/|\.jpg|\.sqlite|[0-9]+_[0-9]{10}', text.replace('https:/', 'url').replace('http:/','url')), path
    html = (PUB/'index.html').read_text('utf8')
    content = json.loads(html.split('id="aggregates" type="application/json">')[1].split('</script>')[0])
    assert content == dict(splits=splits, known=diag['exact_registration'],
                           post=read('failures.json'), cameras=diag['prefixes'])
    assert not re.search(r'(https?:|<img|<iframe|fetch\(|WebSocket|XMLHttpRequest)', html)
    screen = read('screen.json')
    assert screen['errors'] == screen['network_requests'] == 0 and screen['tabs'] == 6
    assert all((PUB/(name+'.png')).stat().st_size > 5000 for name in ('photo','joint','pairs','causes','exact','cost'))
    assert (PUB/'comparison.mp4').stat().st_size > 100000
    print('Aggregate-only release verified:', checked, 'count rows,', verified, 'position rows,',
          screen['checks'], 'browser states')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run check_bundle.py without -O')
    main()
