import hashlib,json,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent;O=P.parent/'reports/third-location-witness'
def main():
    subprocess.run([sys.executable,'-B',str(P/'tests.py')],check=True)
    manifest={x[66:]:x[:64] for x in (O/'sha256sums.txt').read_text().splitlines()};assert set(manifest)=={f.name for f in O.iterdir() if f.is_file() and f.name not in {'.gitattributes','sha256sums.txt'}}
    for n,h in manifest.items():assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
    r=json.loads((O/'results.json').read_bytes());a=json.loads((O/'audit.json').read_bytes())
    assert len(r['pairs'])==252 and sum(p['primary'] for p in r['pairs'])==36 and r['criteria']==[False]*6 and a['prediction_sets']==1512 and a['mismatches']==0
    for scope in ('primary','all'):
        pairs=[z for z in r['pairs'] if scope=='all' or z['primary']]
        for m,tab in r['summary'][scope].items():
            for k,n in tab.items():assert sum(p['by'][m].get(k,0) for p in pairs)==n
            assert sum(tab.get('end_'+k,0) for k in ('same','different','unverified'))==tab['n']
        assert sum(a['why_direct_not_confirmed'][scope].values())==r['summary'][scope]['D']['n']
    v=O/'TWC01.mp4'
    assert subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(v)]).strip()==b'200'
    subprocess.run(['ffmpeg','-v','error','-i',str(v),'-f','null','-'],check=True)
    print('TWC01 verified: 36 primary, 252 configurations, 1512 prediction sets, 200 frames')
if __name__=='__main__':main()
