from pathlib import Path
import hashlib,json,subprocess,sys
P=Path(__file__).resolve().parent;O=P.parent/'reports/natural-vacancy-pairs'
def main():
    subprocess.run([sys.executable,'-B',str(P/'tests.py')],check=True);manifest={x[66:]:x[:64] for x in (O/'sha256sums.txt').read_text().splitlines()}
    assert set(manifest)=={f.name for f in O.iterdir() if f.is_file() and f.name not in {'.gitattributes','sha256sums.txt'}}
    for n,h in manifest.items():assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
    r=json.loads((O/'results.json').read_bytes());a=json.loads((O/'audit.json').read_bytes());assert a['mismatches']==0
    assert a['endpoints']==216 and a['anchor_endpoints']==28664 and sum(r['criteria'])==2;assert r['sites']['pucpr']['end']['transition']=={'occupied':15,'withhold':17,'clear':7} and sum(r['sites']['ufpr04']['end']['transition'].values())==1
    vid=O/'NVP01.mp4';assert subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(vid)]).strip()==b'200'
    subprocess.run(['ffmpeg','-v','error','-i',str(vid),'-f','null','-'],check=True);print('NVP01 verified: aggregate checks, 200 fully decoded synthetic frames')
if __name__=='__main__':main()
