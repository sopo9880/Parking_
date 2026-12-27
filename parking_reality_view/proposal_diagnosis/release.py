"""Offline verification of the published subset. Standard library plus ffprobe; no site data required."""
import csv
import hashlib
import json
from pathlib import Path
import math
import re
import subprocess
import sys

PK=Path(__file__).resolve().parent
ROOT=PK.parents[1]
PUB=PK.parent/'reports/proposal-diagnosis'
PROGRAM=set(('.gitattributes protocol.md extra_plan.md supply.py propose.py compare.py collect.py panel_eval.py '
             'stages.py evaluate_pd.py test_counts.py test_policy.py verify_pd.py contrasts.py mechanism.py charts.py release.py').split())
REPORT=set(('.gitattributes README.md reproduction.md journal.md metrics.json checks.json contrasts.json public.csv '
            'partial.csv field.csv stages.csv panels.png conflicts.png funnel.png transfer.png additions.png '
            'decision.png mechanism.json PDG01.mp4').split())
HASHES=PUB/'sha256sums.txt'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def scan(value):
    if isinstance(value,dict):
        assert not set(value)&set('pixel image_id pixel_hash camera_id person key frame paths plate boxes '
                    'track_id identifier bbox username user polygon file_name path mask secret sqlite answers'.split())
        for obj in value.values():
            scan(obj)
    elif isinstance(value,list):
        assert len(value)<=10
        for obj in value:
            scan(obj)
    elif isinstance(value,float):
        assert math.isfinite(value)


def manifest():
    assert {f.name for f in PK.iterdir()if f.is_file()}==PROGRAM
    assert {f.name for f in PUB.iterdir()}-{'sha256sums.txt'}==REPORT
    files=[PK/n for n in PROGRAM]+[PUB/n for n in REPORT]
    for f in files:
        assert f.is_file() and not f.is_symlink() and 0<f.stat().st_size<15_000_000
        if f.suffix in ('.mp4','.png'):
            meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries',
                  'stream=codec_name,nb_read_frames,duration,width,height','-of','json',str(f)]))
            q,=meta['streams']
            assert (q['width'],q['height'])==(1600,900)
            if f.suffix=='.mp4':
                assert q['codec_name']=='h264' and float(q['duration'])==48 and int(q['nb_read_frames'])==576
            else:
                assert q['codec_name']=='png' and int(q['nb_read_frames'])==1
            continue
        text=f.read_text(encoding='utf8')
        assert not re.search(r'[A-Za-z]:[\\/]Users[\\/]|ghp_[a-zA-Z0-9]{20,}|github_pat_[a-zA-Z0-9_]{20,}',text)
        if f.suffix=='.md':
            for url in re.findall(r'\]\(([^)\s]+)\)',text):
                if not url.startswith(('https:','#')):
                    assert (f.parent/url.split('#')[0]).exists(),url
        if f.suffix=='.json':
            scan(json.loads(text))
    return ''.join(f'{digest(f)}  {f.relative_to(ROOT).as_posix()}\n'for f in sorted(files))


def assertions():
    raw=(PUB/'metrics.json').read_bytes()
    m=json.loads(raw)
    for n in ('checks','contrasts','mechanism'):
        assert json.loads((PUB/(n+'.json')).read_bytes())['metrics']==hashlib.sha256(raw).hexdigest()
    for file,pin in m['plan']['files'].items():
        assert digest(PK/file)==pin
    assert m['public']['public']['original']['pool']['A']['truth']==51158
    assert m['public']['new']['original']['pool']['A']['images']==128
    assert m['public']['whole']['cover']['pool']['A']['partial']==214
    assert m['public']['public']['cover']['pool']['A']['partial']==4492
    assert m['field']['disagreements']['top_left']['B_high']['n']==117
    assert m['field']['disagreements']['bottom_left']['old_overlaps']['n']==78
    diag=json.loads((PUB/'mechanism.json').read_bytes())
    tr=diag['conditional_trace']
    assert tr['trials']==52 and tr['bit_identical']+tr.get('excluded_nonidentical',0)==52
    for cam,rows in diag['detected_overlap'].items():
        for arm,t in rows.items():
            assert t['total']-t['reference_total']==m['field']['site'][arm]['camera'][cam]['signed']
            assert t['total']==sum(t['class_'+k] for k in ('2','3','5','7'))
    assert all(m[k] is None for k in ('vehicle_id_truth','site_position_recall','site_duplicate_precision',
                                      'facility_unique_count','jetson_benchmark'))
    for v in m['decisions'].values():
        assert v['primary_pass']==all(v['primary'].values())
        assert not v['eligible_for_review'] or (v['primary_pass'] and all(v['prior'].values()))
    count=0
    for name,length in [('field',66),('public',100),('partial',70),('stages',16)]:
        with (PUB/(name+'.csv')).open(encoding='utf8',newline='') as f:
            rows=list(csv.DictReader(f))
        keys=set()
        for r in rows:
            a=r['arm']
            k=tuple(r.get(q) for q in ('panel','arm','source','subset','group'))
            assert k not in keys and None not in r
            keys.add(k)
            if name=='field':
                b=m['field']['site'][a]
                # tables() exports the JSON segment "rest94" under the CSV alias "last94".
                panel={'last94':'rest94'}.get(r['panel'],r['panel'])
                ref=b[panel] if panel in ('all','first30','rest94') else b['camera'][panel]
            elif name=='stages':
                ref=m['public'][r['group']]['stages'][r['subset']][a]
            else:
                ref=m['public'][r['group']]['original' if name=='public' else 'cover'][r['source']][a]
            assert all(r[n]==('' if v is None else str(v)) for n,v in ref.items())
        assert len(keys)==length,(name,len(keys))
        count+=len(rows)
    return count


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--seal'])
    body=manifest().encode('ascii')
    n=assertions()
    if sys.argv[1:]:
        HASHES.write_bytes(body)
    assert HASHES.read_bytes()==body
    print('PDG01 verified',len(body.splitlines()),'hashes',n,'CSV rows, 6 figures and 576 H.264 frames')
