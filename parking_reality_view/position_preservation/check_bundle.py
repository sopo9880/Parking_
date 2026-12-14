"""Verify published summaries using only the Python standard library, without research caches."""
import argparse
import csv
import json
import re
from hashlib import sha256
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/'reports'/'position-preservation'
HASH = ROOT/'sha256sums.txt'
SCREEN = ('linked','joint','evidence','resolution','balance','decision')
SETS = ('metrics','scale','peers','diagnostics','recount')


def signature(path):
    body = path.read_bytes()
    if path.suffix not in ('.mp4','.png'):
        body = body.replace(b'\r\n',b'\n')
    return sha256(body).hexdigest()


def read(name):
    return json.loads((ROOT/(name+'.json')).read_text('utf8'))


def check_photos(rows):
    for section in rows.values():
        for key,v in section.items():
            assert v['n'] == v['under']+v['exact']+v['over']
            assert isclose(v['absolute']/v['n'],v['mae'])
            assert v['displayed']-v['reference']==v['signed']
            if 'positions' not in v:
                continue
            p=v['positions']
            assert p['tp']+p['fp']==v['displayed']
            assert p['tp']+p['fn']==v['reference']
            assert isclose(2*p['tp']/(v['displayed']+v['reference']),p['f1'])
            assert p['joint']+p['exact_but_mismatch']==v['exact']
            assert p['extra']==p['extra_hit']+p['no_assignment']+p['repeated']
            assert p['tp']==section['A']['positions']['tp']+p['extra_hit']
            assert p['joint']==section['A']['positions']['joint']+p['gained_joint']-p['lost_joint']
        c,d = section['C'],section['D']
        assert c['displayed']+c.get('positions',{}).get('outside_evaluation',0)==(
            d['displayed']+d.get('positions',{}).get('outside_evaluation',0))


def links():
    for doc in list(ROOT.glob('*.md'))+list(HERE.glob('*.md')):
        for ref in re.findall(r'\]\(([^)]+)\)',doc.read_text('utf8')):
            if '://' not in ref and ref!='sha256sums.txt':
                assert (doc.parent/ref.split('#')[0]).is_file(), (doc,ref)


def main(create=False):
    if not __debug__:
        raise RuntimeError('Run verification with assertions enabled')
    s=read('metrics')
    peer=read('peers')
    small=read('scale')
    assert s['seal']==read('references')['seal']==peer['reference']==small['parent_seal']==read('diagnostics')['seal']
    assert s['outcome']['extension_allowed']==all(all(x.values()) for x in s['outcome']['checks'].values())
    assert s['outcome']['actual_facility_count'] is None
    assert not s['outcome']['extension_allowed']
    assert all(s['replay']['startup-hot']['identical_hot'])
    for k,v in read('recount')['stamps'].items():
        assert v==signature(ROOT/(k+'.json'))
    for result in (s,small):
        check_photos(result['totals'])
        check_photos(result['groups'])
    physical=s['occupancy']
    base=physical['A']['all']['account']
    for method,rows in physical.items():
        for name,r in rows.items():
            acc=r['account']
            assert r['raw']['n']==r['mapped']['n']==peer['triples']
            assert acc['known_count']+acc['unknown_only']==acc['total']
            assert acc['total']-acc['truth']==(acc['unknown_only']+acc['remaining_duplicates']+
                acc['seen_on_free']-acc['missed_occupied']-acc['collapsed_different'])
            assert r['mapped']['displayed']==acc['known_count'] and r['raw']['displayed']==acc['total']
            assert base['exact_locations']+r['changes']['joint_gained']-r['changes']['joint_lost']==acc['exact_locations']
            if name=='direct':
                assert acc['total']==base['total']
            if method=='C':
                x=peer['sides'][name]
                assert acc['total']-base['total']==x['new_groups']['formed_new']
                assert r['different_photo_places']==sum(x['car_refs'].values())
                assert r['added']==sum(x['inclusions'].values())
                assert sum(x['pairs']['general'].values())==x['pairs']['count']
    assert peer['sides']['both']['distinct_groups']['distinct_inputs']==1
    ref=read('references')
    assert ref['archive_rows']==sum(v['rows'] for v in ref['splits'].values())
    assert ref['splits']['scored']['rows']==s['totals']['epfl_all']['A']['reference']
    files=set()
    for pattern,stems in (('md',['README','journal','validation']),('png',SCREEN),
             ('csv',['photos','occupancy','equal','peers','groups']),('mp4',['comparison']),
             ('json',[*SETS,'references','screen']),('html',['index'])):
        files.update(x+'.'+pattern for x in stems)
    assert {f.name for f in ROOT.iterdir() if f!=HASH}==files
    for x in files:
        f=ROOT/x
        if f.suffix=='.png':
            v=f.read_bytes()
            assert v[:8]==b'\x89PNG\r\n\x1a\n' and int.from_bytes(v[16:20],'big')==1440
        elif f.suffix=='.mp4':
            assert f.read_bytes()[4:8]==b'ftyp'
        else:
            source=f.read_text('utf-8-sig').lower()
            for tok in ('users/',r'users\\','file://','data:image','-local.json','.sqlite','.jpg','<iframe'):
                assert tok not in source,(f,tok)
    for name,count in [('photos',36),('occupancy',16),('equal',7),('peers',4),
                       ('groups',4*(len(s['groups'])+len(small['groups'])))]:
        with (ROOT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
            assert len(rows)==count
            for r in rows:
                assert None not in r
                if name=='photos':
                    data=s if r['input']=='native' else small
                    v=data['totals'][r['scope']][r['method']]
                    assert int(r['n'])==v['n'] and float(r['mae'])==v['mae']
    screen=read('screen')
    assert screen['network_requests']==screen['errors']==0
    assert screen['tabs']==6 and int(screen['video']['nb_frames'])==864
    html=(ROOT/'index.html').read_text('utf8')
    assert "connect-src 'none'" in html and 'src=' not in html
    js=html.split('type="application/json">')[1].split('</script>')[0]
    assert json.loads(js)=={k:read(k) for k in SETS}
    links()
    listing=''.join(f'{signature(ROOT/f)}  {f}\n' for f in sorted(files))
    if create:
        HASH.write_text(listing,encoding='utf8',newline='\n')
    assert HASH.read_text('utf8')==listing
    print(f'OK {len(files)} assets, checksums, local links, decision gates, location and count totals')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--write',action='store_true')
    main(cli.parse_args().write)
