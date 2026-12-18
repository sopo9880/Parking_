from pathlib import Path
import json,sys,subprocess,hashlib
from pt_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/pass-clock'
def main():
 d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert calc(d)==q and len(d['data'])==8
 for k,rs in d['data'].items():
    assert len(rs)==12
    for r in rs:
        assert 0<=r['right_pairs']<=r['pairs'] and len({a['truth'] for a in r['m'].values()})==1
        for m,a in r['m'].items():
            assert a['tp']<=min(a['pred'],a['truth']) and (r['hat'][m] is None or abs(r['hat'][m])<=30)
            if r['hat'][m] is None:assert a==r['m']['Z']
 for w in (4,12):
    for a,b in zip(d['data'][f'{w}-lead'],d['data'][f'{w}-reverse']):assert all(a[k]==b[k] for k in ('hat','pairs','right_pairs','truth_shift'))
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for l in (O/'sha256sums.txt').read_text().splitlines():
    h,n=l.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_pass.py')],check=True);vid=str(O/'PTC01.mp4');v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=width,height,nb_read_frames','-of','json',vid]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',vid,'-f','null','-'],check=True);print('OK: 96 clip conditions, four methods, rejection fallback, seven tests, 200 decoded frames')
if __name__=='__main__':main()

