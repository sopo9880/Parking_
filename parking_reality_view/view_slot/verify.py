from pathlib import Path
import json,hashlib,subprocess,sys
from tally import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/view-slot'
def main():
 d=json.loads((O/'measurements.json').read_bytes());r=json.loads((O/'summary.json').read_bytes());assert calc(d)==r and d['decisions']==2480;expected=[45,75,64,45,45,36]
 for bank in d['banks']:
    for g,n in zip(STAGES,expected):
        for k in METHODS:assert all(isinstance(v,int) and v>=0 for v in bank[g][k]) and sum(bank[g][k])==n
        assert bank[g]['F'][2]==0 and bank[g]['J'][2]>=max(bank[g][k][2] for k in 'GH')
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_slot.py')],check=True);v=str(O/'VSR01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: 2480 decisions, split denominators, 6 tests and full demo decode')
if __name__=='__main__':main()

