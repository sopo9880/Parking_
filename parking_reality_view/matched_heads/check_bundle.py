"""Standalone verification of the aggregate-only publication. No local lab required."""
from pathlib import Path
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import sys

P=Path(__file__).resolve().parent
BASE=P.parent.parent
R=P.parent/'reports/matched-heads'
SRC=set('.gitattributes protocol.md lab.py prepare.py sensor.py predict.py sealed.py metrics.py '
        'score.py audit.py test_metrics.py demo.py check_bundle.py diagnose.py'.split())
FILES=set('.gitattributes README.md reproduction.md journal.md checks.json metrics.json field.csv '
          'transfer.csv field.png changes.png overlap.png transfer.png processing.png MHP01.mp4 diagnostic.json sha256sums.txt'.split())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def safe(v):
    if isinstance(v,list):
        assert len(v)<=12
        for item in v:
            safe(item)
    if isinstance(v,dict):
        assert not set(v)&{'image_path','frame','boxes','bbox','track_id','tracks','vehicle_id',
                          'plate','time_s','user','answers','filename','polygon','xyxy','key'}
        for item in v.values():
            safe(item)
    if isinstance(v,float):
        assert math.isfinite(v)


def audit():
    d=json.loads((R/'metrics.json').read_bytes())
    ck=json.loads((R/'checks.json').read_bytes())
    assert ck['metrics_sha256']==digest(R/'metrics.json')
    assert json.loads((R/'diagnostic.json').read_bytes())['metrics_sha256']==ck['metrics_sha256']
    assert d['replay']['checked']==7383
    assert d['preparation']['checked_anchor_panels']==372
    assert d['versions']['device'].endswith('5060 Ti')
    assert d['facility_unique']==d['vehicle_id_accuracy']==d['jetson']==None
    assert len(d['site'])==14
    for v in d['site'].values():
        r=v['all']
        assert r['n']==372 and r['times']==124 and r['changes']==31 and r['stable']==338
        assert r['over']+r['under']+r['exact']==372 and r['joint']+r['sum_only']==r['sum_exact']
        assert r['ae']==sum(c['ae'] for c in v['camera'].values())
        assert r['ae']==v['first30']['ae']+v['rest94']['ae']
    assert ck['history_tables']==6*len(d['site'])
    assert ck['boxes_image_arms']==4*sum(q['SE']['images'] for q in d['public'].values())
    for v in d['public'].values():
        assert len({v[k]['truth'] for k in ('SE','SN','BE','BN')})==1
    gate=d['gates']
    assert gate['primary_pass']==all(gate['primary'].values())
    assert gate['eligible_before_audit']==(gate['primary_pass'] and all(gate['vs_D'].values()))
    for name,expected in [('field',84),('transfer',16)]:
        with (R/(name+'.csv')).open(encoding='utf8') as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==expected
        for row in rows:
            src=row['source']
            if name=='field':
                tab=d['site'][src]
                view=tab.get(row['split'],tab['camera'].get(row['split']))
            else:
                view=d['public'][src][row['arm']]
            assert all(row[k]==str(v) or (v is None and not row[k]) for k,v in view.items())
    for name in ['field.png','changes.png','transfer.png','overlap.png','processing.png','MHP01.mp4']:
        q=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames',
                     '-show_entries','stream=codec_name,width,height,nb_read_frames,duration',
                     '-of','json',str(R/name)]))['streams']
        assert len(q)==1
        c=q[0]
        assert (c['width'],c['height'])==(1600,900)
        if name.endswith('mp4'):
            assert c['codec_name']=='h264' and int(c['nb_read_frames'])==420 and float(c['duration'])==35
        else:
            assert c['codec_name']=='png' and int(c['nb_read_frames'])==1


def main():
    seal=R/'sha256sums.txt'
    assert sys.argv[1:] in ([],['--seal'])
    assert set(p.name for p in P.iterdir() if p.is_file())==SRC
    assert set(p.name for p in R.iterdir())-{'sha256sums.txt'}==FILES-{'sha256sums.txt'}
    entries=sorted([P/n for n in SRC]+[R/n for n in FILES if n!=seal.name],key=lambda p:p.as_posix())
    for path in entries:
        assert path.is_file() and not path.is_symlink() and path.stat().st_size<20_000_000
        if path.suffix in ('.png','.mp4'):
            continue
        raw=path.read_text(encoding='utf8')
        assert not re.search(r'[a-zA-Z]:[\\/]Users[\\/]|ghp_[a-zA-Z0-9]{20,}|github_pat_[a-zA-Z0-9_]{20,}',raw)
        if path.suffix=='.json':
            safe(json.loads(raw))
        if path.suffix=='.md':
            for href in re.findall(r'\]\(([^)\s]+)\)',raw):
                if not href.startswith(('https:','#')):
                    assert (path.parent/href.split('#')[0]).exists(),href
    audit()
    content=''.join(f'{digest(p)}  {p.relative_to(BASE).as_posix()}\n' for p in entries).encode('ascii')
    if sys.argv[1:]:
        seal.write_bytes(content)
    assert content==seal.read_bytes()
    print('MHP01 verified',len(entries),'files, 100 CSV records and 420 H.264 frames')


if __name__=='__main__':
    main()
