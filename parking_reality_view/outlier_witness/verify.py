from pathlib import Path
import json,hashlib,subprocess,sys
from stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/outlier-witness'
def main():
 d=json.loads((O/'measurements.json').read_bytes());assert calc(d)==json.loads((O/'summary.json').read_bytes());assert d['checked']>=3000 and d['mismatches']==0 and d['tracks']==497
 for a,m in d['pooled'].items():
    for k,v in m.items():
        assert v['windows']==v['slow']+v['moving']==221305;assert v['strong_hit']<=v['strong']<=v['moving'] and v['tp']<=v['moving'] and v['fp']<=v['slow'];assert all(n==sum(d['strata'][s][a][k][t] for s in ('am','pm')) for t,n in v.items())
    for t in ('tp','fp','strong_hit'):assert m['D'][t]<=m['C'][t]<=m['N'][t]<=m['P'][t]
 old=json.loads((P.parent/'reports/motion-witness/measurements.json').read_bytes())['real']['B']['P'];assert old==d['pooled']['B']['P']
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_graph.py')],check=True);v=str(O/'OWG01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: method nesting, independent enumeration, BMW totals, 7 tests, 200-frame decode')
if __name__=='__main__':main()

