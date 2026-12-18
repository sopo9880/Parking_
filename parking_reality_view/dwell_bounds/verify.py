from pathlib import Path
import json,hashlib,subprocess,sys
from db_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/dwell-bounds'
def main():
 d=json.loads((O/'measurements.json').read_bytes());s=json.loads((O/'summary.json').read_bytes());assert calc(d)==s and len(d['all'])==6
 for k,r in d['all'].items():
    assert all(v==d['strata']['am'][k][n]+d['strata']['pm'][k][n] for n,v in r.items());assert r['candidate']==r['unknown']+r['merge']+r['good'] and r['avoid']<=r['merge'] and r['good']==r['bad_good']+r['kept_good'] and r['long_seen']<=r['true_long'] and r['outside']<=r['kept_good']
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_dwell.py')],check=True);v=str(O/'IDB01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: all sparse/dense denominators, counterexample, six tests and full video')
if __name__=='__main__':main()

