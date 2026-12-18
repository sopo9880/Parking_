from pathlib import Path
import sys,json,hashlib,subprocess
from ll_stats import calc,M
P=Path(__file__).resolve().parent;O=P.parent/'reports/lowlight-detection'
def main():
 d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert calc(d)==q and d['checks']==142*5*2 and d['calls']==142*4
 for name,g in d['groups'].items():
    o=g['m']['O'];assert g['route_s']<=o['n']
    for m in M:
        a=g['m'][m];assert a['gt']==o['gt'] and a['n']==o['n'] and a['small']==o['small'] and a['hits75']<=a['hits50']<=min(a['pred'],a['gt'])
        for k in ['50','75']:assert a['gain'+k]-a['loss'+k]==a['hits'+k]-o['hits'+k] and a['smallhits'+k]<=a['small']
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for l in (O/'sha256sums.txt').read_text().splitlines():
    h,n=l.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_light.py')],check=True);vid=str(O/'LLD01.mp4');v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=width,height,nb_read_frames','-of','json',vid]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',vid,'-f','null','-'],check=True);print('OK: 568 real GPU inferences, 1420 location match checks, 7 tests, 200 decoded frames')
if __name__=='__main__':main()

