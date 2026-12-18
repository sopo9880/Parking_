from pathlib import Path
import json,hashlib,subprocess,sys
from slq_stats import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/split-landmarks'
def main():
 d=json.loads((O/'measurements.json').read_bytes());r=json.loads((O/'summary.json').read_bytes());assert calc(d)==r and d['checks']==362;assert sum(d['cohort'].values())==112
 for bank in d['banks']:
    for g,n in zip(STAGES,[30,50,32,30,30,9]):
        for k in METHODS:assert sum(bank[g][k])==n and min(bank[g][k])>=0
        assert bank[g]['F'][2]==0
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_quorum.py')],check=True);v=str(O/'SLQ01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: 362 recomputed local rule triples, six tests and 200-frame decode')
if __name__=='__main__':main()

