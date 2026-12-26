"""No images of the car park, detailed logs, per-frame data or secrets in this release."""
from pathlib import Path
import csv
import json
import re
import subprocess as sp
import hashlib
import sys
import math

P=Path(__file__).resolve().parent
BASE=P.parents[1]
R=P.parent/'reports/instance-evidence'
SRC=set(('.gitattributes protocol.md boundary.md capture.py records.py rules.py resolve.py test_ive.py '
         'edge_input.py edges.py edge_score.py field_eval.py transfer_eval.py evaluate_ive.py opportunity.py '
         'verify_ive.py render_ive.py check_bundle.py').split())
RELEASE=set(('.gitattributes README.md validation.md journal.md field.csv cover.csv public.csv edge.csv '
             'metrics.json checks.json opportunity.json camera.png comparison.png overlap.png risk.png visibility.png added.png '
             'IVE01.mp4 sha256sums.txt').split())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def validate_tree(o):
    if isinstance(o,dict):
        assert not set(o)&{'pixel','frames_by_time','track_id','image_path','key','bbox','boxes','user',
                            'path','plate','person','polygon','xyxy','file_name','sqlite','answers'}
        for v in o.values():
            validate_tree(v)
    elif isinstance(o,list):
        assert len(o)<=10
        for v in o:
            validate_tree(v)
    elif isinstance(o,float):
        assert math.isfinite(o)


def contents():
    assert {f.name for f in P.iterdir() if f.is_file()}==SRC
    assert {f.name for f in R.iterdir()}-{'sha256sums.txt'}==RELEASE-{'sha256sums.txt'}
    files=[P/n for n in SRC]+[R/n for n in RELEASE if n!='sha256sums.txt']
    for path in files:
        assert path.is_file() and not path.is_symlink() and path.stat().st_size<20_000_000
        if path.suffix not in ('.mp4','.png'):
            body=path.read_text(encoding='utf8')
            assert not re.search(r'[a-zA-Z]:[\\/]Users[\\/]|ghp_[a-zA-Z0-9]{20,}|github_pat_[a-zA-Z0-9_]{20,}',body)
            if path.suffix=='.md':
                for ref in re.findall(r'\]\(([^)\s]+)\)',body):
                    if not ref.startswith(('https:','#')):
                        assert (path.parent/ref.split('#')[0]).exists(),ref
            if path.suffix=='.json':
                validate_tree(json.loads(body))
            continue
        streams=json.loads(sp.check_output(['ffprobe','-v','error','-count_frames','-show_entries',
                     'stream=codec_name,nb_read_frames,width,height,duration','-of','json',str(path)]))['streams']
        assert len(streams)==1 and (streams[0]['width'],streams[0]['height'])==(1600,900)
        q=streams[0]
        if path.suffix=='.mp4':
            assert q['codec_name']=='h264' and int(q['nb_read_frames'])==576 and float(q['duration'])==48
        else:
            assert q['codec_name']=='png' and int(q['nb_read_frames'])==1
    return ''.join(f'{digest(p)}  {p.relative_to(BASE).as_posix()}\n'for p in sorted(files))


def summaries():
    d=json.loads((R/'metrics.json').read_bytes())
    for name in ('checks','opportunity'):
        assert digest(R/'metrics.json')==json.loads((R/(name+'.json')).read_bytes())['metrics_sha256']
    assert all(d[x] is None for x in ('facility_unique','real_duplicate_precision','real_vehicle_recall','jetson_perf'))
    assert d['field']['R']['old_overlap']['bottom_left']['candidates']==78
    assert d['rows']=={'R':2461,'P':124,'points':42,'public':2544,'strips':561,'road':42}
    assert d['public']['photos']['pool']['A']['truth']==51158
    assert d['extra']['whole']['pool']['A']['images']==256
    g=d['checks']
    assert g['overall_pass']==all(all(g[k].values()) for k in ('V','S','full'))
    n=0
    for name,expected in (('field',72),('public',45),('cover',36),('edge',27)):
        with (R/(name+'.csv')).open(encoding='utf8',newline='') as r:
            rows=list(csv.DictReader(r))
        assert len(rows)==expected and len({tuple(row[k] for k in ('source','arm','panel') if k in row)
               +(row.get('dataset'),) for row in rows})==expected
        for row in rows:
            if name=='field':
                data=d['field'][row['source']]['scores'][row['arm']]
                ref=data['all'] if row['panel']=='all' else data['camera'][row['panel']]
            else:
                tab={'public':d['public']['photos'],'cover':d['public']['controlled'],
                     'edge':d['extra']['camera_boundary']}[name]
                ref=tab[row['dataset']][row['arm']]
            assert all((v is None and not row[k]) or row[k]==str(v) for k,v in ref.items())
        n+=len(rows)
    return n


def main():
    assert __debug__ and sys.argv[1:] in ([],['--seal'])
    text=contents()
    rows=summaries()
    p=R/'sha256sums.txt'
    if sys.argv[1:]:
        p.write_bytes(text.encode('ascii'))
    assert p.read_bytes()==text.encode('ascii')
    print('IVE01 verified',len(text.splitlines()),'hashes',rows,'CSV rows, 6 figures and 576 H.264 frames')


if __name__=='__main__':
    main()
