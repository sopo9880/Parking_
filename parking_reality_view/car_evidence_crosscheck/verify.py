from pathlib import Path
import hashlib,json,subprocess,sys
P=Path(__file__).resolve().parent;O=P.parent/'reports/car-evidence-crosscheck'
def main():
    subprocess.run([sys.executable,'-B',str(P/'tests.py')],check=True);manifest={x[66:]:x[:64] for x in (O/'sha256sums.txt').read_text().splitlines()}
    assert set(manifest)=={f.name for f in O.iterdir() if f.is_file() and f.name not in {'.gitattributes','sha256sums.txt'}}
    for n,h in manifest.items():assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
    r=json.loads((O/'results.json').read_bytes());a=json.loads((O/'audit.json').read_bytes());assert a['mismatches']==0
    q=r['sites']['ufpr04']['groups']['unmatched'];assert (q['issued'],q['prior_three'],q['same_photo'])==(2547,2439,4) and q['distinct']=={'all':62,'prior_three':58,'same_photo':4} and a['anchor_frames']==66048 and sum(a['criteria'])==5
    vid=O/'ICW01.mp4';assert subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(vid)]).strip()==b'200'
    subprocess.run(['ffmpeg','-v','error','-i',str(vid),'-f','null','-'],check=True);print('ICW01 verified: aggregate checks, 200 fully decoded synthetic frames')
if __name__=='__main__':main()
