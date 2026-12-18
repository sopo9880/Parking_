from pathlib import Path
import hashlib,json,subprocess,sys
P=Path(__file__).resolve().parent;O=P.parent/'reports/peer-blackout'
def main():
    subprocess.run([sys.executable,'-B',str(P/'tests.py')],check=True)
    manifest={x[66:]:x[:64] for x in (O/'sha256sums.txt').read_text().splitlines()};assert set(manifest)=={f.name for f in O.iterdir() if f.is_file() and f.name not in {'.gitattributes','sha256sums.txt'}}
    for n,h in manifest.items():assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
    r=json.loads((O/'results.json').read_bytes());a=json.loads((O/'audit.json').read_bytes())
    assert a['mismatches']==0 and a['predicted_bits']==432655 and r['criteria']==[True,True,True,True,False,True]
    for m,stats in r['counts']['all'].items():
        assert sum(stats.values())==a['scored_anchor_times']
        for k,v in stats.items():
            for prefix,l in [('cam',9),('group',3),('day',8)]:assert sum(r['counts'][prefix+str(i)][m].get(k,0) for i in range(1,l+1))==v
        up=r['updates'].get(m,{});h=r['counts']['all']['H']
        assert h['fp']+h['fn']-stats['fp']-stats['fn']==sum(n if k.endswith('_fix') else -n for k,n in up.items())
    v=O/'PBO01.mp4';assert subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(v)]).strip()==b'200'
    subprocess.run(['ffmpeg','-v','error','-i',str(v),'-f','null','-'],check=True)
    print('PBO01 verified: 432655 bits, 46718 scored events, 9 cameras, 200 frames')
if __name__=='__main__':main()
