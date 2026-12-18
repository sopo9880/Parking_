from pathlib import Path
import hashlib,json,subprocess,sys
P=Path(__file__).resolve().parent;O=P.parent/'reports/exposed-pavement'
def main():
 subprocess.run([sys.executable,'-B',str(P/'tests.py')],check=True);manifest={s[66:]:s[:64] for s in (O/'sha256sums.txt').read_text().splitlines()};assert set(manifest)=={p.name for p in O.iterdir() if p.is_file() and p.name not in {'.gitattributes','sha256sums.txt'}}
 for n,h in manifest.items():assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 r=json.loads((O/'results.json').read_bytes());a=json.loads((O/'audit.json').read_bytes());assert a['mismatches']==0 and a['decision_checks']==71934 and a['gpu_replayed']==4 and sum(r['criteria'])==2 and r['sites']['pucpr']['methods']['F']['vacant']==4197 and r['sites']['ufpr04']['methods']['J']['unmatched']==2513
 v=O/'EPR01.mp4';assert subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(v)]).strip()==b'200';subprocess.run(['ffmpeg','-v','error','-i',str(v),'-f','null','-'],check=True);print('EPR01 verified: hashes, counts, 200 synthetic frames decoded')
if __name__=='__main__':main()
