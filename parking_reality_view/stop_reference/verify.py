from pathlib import Path
import json,hashlib,subprocess,sys
from ds_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/stop-reference'
def main():
 d=json.loads((O/'measurements.json').read_bytes());s=json.loads((O/'summary.json').read_bytes());assert calc(d)==s and d['tracks']==497
 for k,v in d['real'].items():
    assert all(m==d['strata']['am'][k][j]+d['strata']['pm'][k][j] for j,m in v.items());assert v['valid']==d['real']['A']['valid'] and v['candidate']==v['unknown']+v['merge']+v['good'] and v['avoid']<=v['merge'] and v['seen']<=v['long']
    if k!='A':assert d['vs'][k]['match']<=min(v['long'],d['real']['A']['long']) and d['vs'][k]['both']<=d['vs'][k]['union']
 for tag in ('clean','jitter'):assert all(sum(v.values())==64*(2001-10) for v in d['synthetic'][tag].values())
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_definitions.py')],check=True);v=str(O/'DSR01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: common timing, pooled strata, two event matchers, six tests, full demo decode')
if __name__=='__main__':main()

