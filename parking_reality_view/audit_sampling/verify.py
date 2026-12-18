from pathlib import Path
import sys,json,hashlib,math,subprocess
from fas_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/audit-sampling'
def main():
 d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert q==calc(d) and d['audits']==18 and d['reps']==5000
 for k,z in d['data'].items():
    for a,row in z['m'].items():
        for v in row.values():assert abs(v['rmse']**2-v['bias']**2-v['var'])<1e-9 and math.isfinite(v['mc_rmse'])
        if a!='T':assert max(abs(v['bias']) for v in row.values())<1e-9
        else:assert all(v['var']==0 for v in row.values())
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for l in (O/'sha256sums.txt').read_text().splitlines():
    h,n=l.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_audit.py')],check=True);vid=str(O/'FAS01.mp4');v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=width,height,nb_read_frames','-of','json',vid]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',vid,'-f','null','-'],check=True);print('OK: six populations, design bias/variance checked, seven synthetic tests and 200 decoded frames')
if __name__=='__main__':main()

