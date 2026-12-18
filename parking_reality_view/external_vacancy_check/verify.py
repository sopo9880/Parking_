from pathlib import Path
import hashlib,json,subprocess,sys
P=Path(__file__).resolve().parent;O=P.parent/'reports/external-vacancy-check'
def main():
    subprocess.run([sys.executable,'-B',str(P/'tests.py')],check=True);manifest={x[66:]:x[:64] for x in (O/'sha256sums.txt').read_text().splitlines()}
    assert set(manifest)=={f.name for f in O.iterdir() if f.is_file() and f.name not in {'.gitattributes','sha256sums.txt'}}
    for n,h in manifest.items():assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
    r=json.loads((O/'results.json').read_bytes());a=json.loads((O/'audit.json').read_bytes());assert a['mismatches']==0
    assert r['criteria']==[False,True,False,False,True,False] and a['frames']==263 and a['report_decisions']==48405
    for z in r['sites'].values():
        assert z['train']+z['test']==256
        for m,row in z['methods'].items():
            assert row['selected']==sum(row.get(k,0) for k in ('outside','occupied','vacant','unmatched'))
            for k,n in row.items():assert sum(d[m].get(k,0) for d in z['by_day'])==n
        assert z['methods']['V']['selected']==z['methods']['Q']['selected']
    vid=O/'EVC01.mp4';assert subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(vid)]).strip()==b'200'
    subprocess.run(['ffmpeg','-v','error','-i',str(vid),'-f','null','-'],check=True);print('EVC01 verified: aggregate checks, 200 fully decoded synthetic frames')
if __name__=='__main__':main()
