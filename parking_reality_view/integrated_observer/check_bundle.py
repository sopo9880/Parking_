"""Remote-safe verification: byte manifests, format allowlist, static privacy scan, synthetic decoded exhibit."""
import pathlib,sys,hashlib,json,re,subprocess as sp
from collections import Counter
P=pathlib.Path(__file__).resolve().parent;root=P.parent.parent;R=P.parent/'reports/integrated-observer'
sources={'.gitattributes','protocol.md','engine.py','field.py','catalog.py','public_trajectory.py','score.py','independent.py','test_engine.py','demo.py','publish.py','check_bundle.py'}
docs={'.gitattributes','README.md','validation.md','jetson.md','jetson.json','selection-matrix.md','selection-matrix.json','aggregate.json','public-trajectories.json','summary.csv','IEO01.mp4','IEO01.png','sha256sums.txt'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def scan():
    assert {f.name for f in P.iterdir() if f.is_file()}==sources
    assert {f.name for f in R.iterdir() if f.is_file()}==docs
    files=sorted([P/n for n in sources]+[R/n for n in docs-{'sha256sums.txt'}],key=lambda p:p.as_posix())
    raw=r'[A-Za-z]:[\\/]Users[\\/](?!PUBLIC)|ghp_[a-zA-Z0-9]{25,}|github_pat_[a-zA-Z0-9_]{25,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----'
    for p in files:
        if p.suffix in ('.md','.py','.csv','.json'):
            if re.search(raw,p.read_text('utf8')):raise ValueError('private token/path '+p.name)
        if p.suffix=='.json':
            def walk(x):
                if isinstance(x,list):
                    for v in x:walk(v)
                elif isinstance(x,dict):
                    for k,v in x.items():
                        if k.lower() in {'pixel','image','bbox','xyxy','plate','license_plate','vehicle_id','track_id','precise_coordinates','frame_pixels','ticks','frames_by_id','private_path'}:raise ValueError('private record schema')
                        walk(v)
            walk(json.loads(p.read_bytes()))
    return ''.join(f'{sha(p)}  {p.relative_to(root).as_posix()}\n' for p in files)
def main():
    manifest=R/'sha256sums.txt'
    if sys.argv[1:]==['--seal'] and not manifest.exists():manifest.write_text('',encoding='ascii')
    files=scan()
    if sys.argv[1:]==['--seal']:manifest.write_bytes(files.encode('ascii'))
    assert files.encode('ascii')==manifest.read_bytes()
    m=json.loads((R/'selection-matrix.json').read_bytes());a=json.loads((R/'aggregate.json').read_bytes());rows=m['rows'];assert len(set(r['branch'] for r in rows))==len(rows)==242 and sum(r['weekly'] for r in rows)==181;assert all(1<=r['field']<=10 for r in rows);assert Counter(r['scope'] for r in rows)=={'both':227,'local':9,'remote':6}
    assert a['field_counts']['full']['pool']['changes']==31 and a['field_counts']['full']['pool']['stable']==338
    assert a['site']['stream']['masks']==sum(t['observations'] for t in a['site']['panels']);assert a['public_mask_parity']['parity_checked']==626
    v=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(R/'IEO01.mp4')]))['streams'][0]
    assert (int(v['nb_read_frames']),v['width'],v['height'])==(180,960,540);sp.run(['ffmpeg','-v','error','-xerror','-i',str(R/'IEO01.mp4'),'-f','null','-'],check=True)
    print('PASS',len(files.splitlines()),'file hashes; 0 flagged private paths/record fields/tokens or unlisted files; 180 decoded synthetic video frames')
if __name__=='__main__':main()

