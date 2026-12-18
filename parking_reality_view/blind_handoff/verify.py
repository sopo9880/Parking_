from pathlib import Path
import sys,json,hashlib,subprocess
from dx_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/blind-handoff'
def main():
 d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert q==calc(d)
 for key,fold in d['data'].items():
    assert sorted(fold)==['am','pm']
    for li in fold.values():
        assert len(li)==6
        for s in li:
            assert len({(v['truth'],v['exits'],v['entries'],v['amb'],v['amb_true']) for v in s.values()})==1
            for a in s.values():assert a['tp']<=min(a['truth'],a['pred']) and a['pred']<=min(a['exits'],a['entries']) and a['amb_tp']<=min(a['amb_true'],a['tp'],a['amb_pred']) and a['open_pred']<=a['pred']-a['tp']
 for w in (4,12):
    a,b=(q['totals'][f'{w}-{k}']['T'] for k in ('clean','shift'));assert all(a[k]==b[k] for k in ('truth','entries','exits','long'))
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for l in (O/'sha256sums.txt').read_text().splitlines():
    h,n=l.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_handoff.py')],check=True);vid=str(O/'DXH01.mp4');v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=width,height,nb_read_frames','-of','json',vid]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',vid,'-f','null','-'],check=True);print('OK: 12 clips, 4 conditions, 4 methods, paired accounting, 7 tests, 200 decoded frames')
if __name__=='__main__':main()

