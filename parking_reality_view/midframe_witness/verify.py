from pathlib import Path
import sys,subprocess,hashlib,json
from summarize import summary
P=Path(__file__).resolve().parent;O=P.parent/'reports/midframe-witness'
def main():
 d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert summary(d)==q and len(d['cameras'])==8
 for c,v in d['cameras'].items():
    t=v['ctx'];m=v['measures'];assert t['raw']==sum(t[k] for k in ('n','missing','no_roi','bad_id')) and t['n']==sum(t['x'+str(i)] for i in (1,2,3));assert m['2']==m['M']
    assert all(a[0]-a[1]==m['N'][0]-m['N'][1] and 0<=a[2]<=t['n'] for a in m.values())
    assert all(m['E'][i]<=m[k][i]<=m['O'][i]<=m['N'][i] for i in range(3) for k in ['1','2','3','X'])
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_witness.py')],check=True);v=str(O/'IMW01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: 8 camera aggregates, 5 schedules x 206 checks, 7 tests, 200 decoded frames')
if __name__=='__main__':main()

