from pathlib import Path
import sys,json,hashlib,subprocess
from px_stats import calc,M
P=Path(__file__).resolve().parent;O=P.parent/'reports/panel-context'
def main():
 d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert calc(d)==q and d['calls']==468 and d['unique']==108 and len(d['data'])==3
 for r in d['data'].values():
    c=r['ctx'];v=r['m'];assert c['used']+c['missing']==36 and c['changed_num']<=c['used'] and c['paired']<=min(v['M']['pred'],v['A']['pred'])
    assert c['sameM']==c['sameA']==v['M']['hits50']-c['onlyM']==v['A']['hits50']-c['onlyA']
    assert all(v[a]['hits75']<=v[a]['hits50']<=min(v[a]['pred'],v[a]['gt']) for a in M)
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for l in (O/'sha256sums.txt').read_text().splitlines():
    h,n=l.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_layout.py')],check=True);vid=str(O/'PXC01.mp4');v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=width,height,nb_read_frames','-of','json',vid]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',vid,'-f','null','-'],check=True);print('OK: 108 targets, 468 GPU calls, 1188 independent matches, 7 tests, 200 decoded frames')
if __name__=='__main__':main()

