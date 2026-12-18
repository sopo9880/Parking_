from pathlib import Path
import hashlib,json,subprocess,sys
P=Path(__file__).resolve().parent;O=P.parent/'reports/annotation-crosscheck'
def main():
    subprocess.run([sys.executable,'-B',str(P/'tests.py')],check=True);manifest={x[66:]:x[:64] for x in (O/'sha256sums.txt').read_text().splitlines()}
    assert set(manifest)=={f.name for f in O.iterdir() if f.is_file() and f.name not in {'.gitattributes','sha256sums.txt'}}
    for n,h in manifest.items():assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
    r=json.loads((O/'results.json').read_bytes());a=json.loads((O/'audit.json').read_bytes());assert a['mismatches']==0
    assert r['criteria']==[True,True,False,False,True] and a['checked_images']==46 and a['checked_common_locations']==2872
    for z in r['sites'].values():
        n=z['total']
        for k in set().union(*(row.keys() for row in z['frames'])):assert sum(d.get(k,0) for d in z['frames'])==n[k]
        assert n['original_slots']==n['common']+n['original_only'] and n['revised_slots']==n['common']+n['revised_only']
        assert n['common']==sum(n.get(k,0) for k in ('state_agree','state_disagree','state_unknown'))
    vid=O/'OXC01.mp4';assert subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(vid)]).strip()==b'200'
    subprocess.run(['ffmpeg','-v','error','-i',str(vid),'-f','null','-'],check=True);print('OXC01 verified: aggregate checks, 200 fully decoded synthetic frames')
if __name__=='__main__':main()
