"""Aggregate package and provenance verifier. Needs only Python and ffprobe."""
from pathlib import Path
import csv
import re
import sys
import subprocess
import hashlib
import math
import json

PK=Path(__file__).resolve().parent
ROOT=PK.parents[1]
OUT=PK.parent/'reports/distinct-support'
PROGRAM=set(('.gitattributes protocol.md checks_plan.md supplement.md context_audit.py correspond.py extract.py '
 'measure_dsa.py verify_dsa.py extend.py score_extended.py test_supplement.py test_dsa.py '
 'test_audit.py figures.py release_dsa.py').split())
REPORT=set(('.gitattributes README.md reproduction.md journal.md context.json metrics.json checks.json supplement.json '
 'sight.csv field.csv public.csv supplement.csv support.png cluster.png trade.png location.png extra.png '
 'transfer.png DSA01.mp4').split())
LOCK=OUT/'sha256sums.txt'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def safe(obj):
    if isinstance(obj,dict):
        assert not set(obj)&set(('key box boxes shape plate mask person patient username camera_id user path image '
                               'img pixel frames track event signed_url location_id tstamp case_id label_id').split())
        for t in obj.values():
            safe(t)
    elif isinstance(obj,list):
        assert len(obj)<=10
        for x in obj:
            safe(x)
    elif isinstance(obj,float):
        assert math.isfinite(obj)


def files(sealing=False):
    assert {f.name for f in PK.iterdir()if f.is_file()}==PROGRAM
    assert {f.name for f in OUT.iterdir()}-{'sha256sums.txt'}==REPORT
    listing=[PK/f for f in PROGRAM]+[OUT/f for f in REPORT]
    rows=[]
    for p in sorted(listing):
        assert p.is_file() and not p.is_symlink() and 0<p.stat().st_size<14_000_000
        if p.suffix in ('.png','.mp4'):
            stream,=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries',
              'stream=codec_name,width,height,duration,nb_read_frames','-of','json',str(p)]))['streams']
            assert (stream['width'],stream['height'])==(1600,900)
            frames=int(stream['nb_read_frames'])
            if p.suffix=='.mp4':
                assert stream['codec_name']=='h264' and frames==576 and float(stream['duration'])==48
            else:
                assert stream['codec_name']=='png' and frames==1
        else:
            content=p.read_text(encoding='utf8')
            assert not re.search(r'[A-Za-z]:[\\/]Users[\\/]|ghp_[a-zA-Z0-9]{20,}|github_pat_[a-zA-Z0-9_]{20,}',content)
            if p.suffix=='.json':
                safe(json.loads(content))
            if p.suffix=='.md':
                for a in re.findall(r'\]\(([^)\s]+)\)',content):
                    if not a.startswith(('#','https:')):
                        target=p.parent/a.split('#')[0]
                        # The manifest is created after hashing its referring documents.
                        assert target.exists() or (sealing and target==LOCK),a
        rows.append(sha(p)+'  '+p.relative_to(ROOT).as_posix()+'\n')
    return ''.join(rows).encode('ascii')


def supplement_rows(s):
    return ([dict(scope=panel,group=k,**z) for panel,v in s['field']['panel'].items()for k,z in v.items()]+
            [dict(scope=q,group=k,**z) for q in ('public','new')for k,z in s[q].items()])


def audit(sealing):
    m,c,s=(json.loads((OUT/(n+'.json')).read_bytes())for n in ('metrics','checks','supplement'))
    assert sha(OUT/'metrics.json')==c['metrics']==s['metrics']
    assert m['seal']==s['plan']['files']['parent']
    for f,d in m['packet']['files'].items():
        assert sha(PK/f)==d
    for k,file in [('software','extend.py'),('protocol','supplement.md')]:
        assert s['plan']['files'][k]==sha(PK/file)
    assert m['field_vehicle_truth'] is None and not m['counts_changed'] and not s['counter_changed']
    post=json.loads((OUT/'context.json').read_bytes())
    assert post['post_score'] and not post['historical_counts_used']
    assert post['supplement']==sha(OUT/'supplement.json')
    for panel,rows in s['field']['panel'].items():
        recheck=post['field'][panel]
        assert recheck['supported']['n']==rows['all']['separate']
        assert recheck.get('hot_T_distinct',{}).get('n',0)==m['field']['cases'][panel]['A_hot']['independent_distinct']
        for k in ('supported','small','unresolved','all'):
            ctx=recheck[k]
            assert ctx['paired_n']==sum(ctx.get('paired_'+q,0) for q in ('both','neither','before_only','after_only'))
            assert ctx['paired_n']<=ctx['n']
    for group in ('public','new'):
        assert m[group]['observed']['A']['all']['n']==sum(m[group]['observed'][q]['all']['n'] for q in ('A_hot','A_other'))
        assert s[group]['all']['n']==sum(s[group][q]['n'] for q in ('fresh','unmatched','reassigned'))
    assert s['site_addition_precision'] is None
    assert sum(q['checked'] for q in c['verified'].values())==8814
    groups=m['field']['cases']
    assert groups['bottom_left']['old']['n']==78 and groups['top_left']['B_high']['n']==117
    for cam,q in groups.items():
        for k,v in q.items():
            assert v['times']<=v['n'] and v['max_at_one']<=v['n']
            if k=='S':
                assert v['n']==s['field']['panel'][cam]['all']['n']
                continue
            for phase in ('before','after','present','independent','distant_before','distant_after'):
                assert v.get(phase+'_distinct',0)<=v.get(phase+'_prefer',0)<=v.get(phase+'_dual',0)<=v.get(phase+'_n',0)
    for q in ('public','new'):
        z=m[q]['observed']
        for cat in ('A','A_hot','B_high','A_other'):
            assert z[cat]['all']['n']==sum(z[cat][k]['n']for k in ('shared','two','other'))
        for k,v in z['S'].items():
            assert v['n']==s[q][k]['n']
    total=s['packet']['summary']
    assert total['new']+total['reused']==total['panels']==385 and total['adds']==428
    subs=supplement_rows(s)
    for v in subs:
        assert v.get('separate',0)+v.get('unmatched',0)==v['n']
        assert v.get('direct',0)-v.get('separate',0)==v.get('direct_only',0)-v.get('separate_only',0)
    if sealing:
        with (OUT/'supplement.csv').open('w',encoding='utf8',newline='') as fo:
            names=list(dict.fromkeys(v for r in subs for v in r))
            wr=csv.DictWriter(fo,fieldnames=names,lineterminator='\n')
            wr.writeheader()
            wr.writerows(subs)
    total=0
    for name,length in [('public',42),('field',12),('sight',18),('supplement',len(subs))]:
        with (OUT/(name+'.csv')).open(encoding='utf8',newline='') as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==length,(name,len(rows))
        keys=set()
        for r in rows:
            key=tuple(r.get(k)for k in ('sample','group','reference','panel','arm','period','scope'))
            assert key not in keys
            keys.add(key)
            if name=='public':
                v=m[r['sample']]['observed'][r['group']][r['reference']]
            elif name=='field':
                v=groups[r['panel']][r['group']]
            elif name=='sight':
                v=m['field']['small_location'][r['arm']][r['period']]
            else:
                v=next(k for k in subs if k['scope']==r['scope'] and k['group']==r['group'])
            assert all(str(y)==r[k] for k,y in v.items())
            assert all(key in v or key in ('sample','group','reference','panel','arm','period','scope') or value==''
                    for key,value in r.items())
        total+=len(rows)
    return total


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--seal'])
    count=audit(bool(sys.argv[1:]))
    raw=files(bool(sys.argv[1:]))
    if sys.argv[1:]:
        LOCK.write_bytes(raw)
    assert LOCK.read_bytes()==raw
    print('DSA01: verified',len(raw.splitlines()),'hashes,',count,'CSV rows, 6 figures and 576 frames')
