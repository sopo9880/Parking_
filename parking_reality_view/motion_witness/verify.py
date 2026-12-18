from pathlib import Path
import json,hashlib,subprocess,sys
from bm_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/motion-witness'
def main():
 d=json.loads((O/'measurements.json').read_bytes());s=json.loads((O/'summary.json').read_bytes());assert calc(d)==s and d['tracks']==497 and d['checks']>1000
 for arm,ms in d['real'].items():
    for k,v in ms.items():
        assert all(n==d['strata']['am'][arm][k][j]+d['strata']['pm'][arm][k][j] for j,n in v.items());assert v['windows']==v['moving']+v['slow'] and v['strong_hit']<=v['strong']<=v['moving'];assert v['tp']<=v['moving'] and v['fp']<=v['slow']
    for z in ('tp','fp','strong_hit'):assert ms['E'][z]<=ms['H'][z]<=ms['P'][z]<=ms['U'][z]
 for tag,ms in d['synthetic'].items():assert all(v['windows']==3200 and v['moving']==3200 for v in ms.values())
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_witness.py')],check=True);v=str(O/'BMW01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: common windows, bounded-error checks, six tests and 200-frame decode')
if __name__=='__main__':main()

