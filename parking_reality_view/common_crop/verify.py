from pathlib import Path
import json,hashlib,subprocess,sys
from cv_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/common-crop'
def main():
 d=json.loads((O/'measurements.json').read_bytes());assert calc(d)==json.loads((O/'summary.json').read_bytes());assert len(d['cameras'])==8 and d['unique']>300 and d['previous_pixels']>80;N=0
 for g,t in d['cameras'].items():
    n=t['K']['n'];N+=n;assert n+d['missing'][g]+d['skip'][g]==16
    for k,v in t.items():assert v['n']==n and v['tp']<=min(v['truth'],v['pred']) and v['edge_tp']<=min(v['edge'],v['tp']) and v['edge']<=v['truth'] and v['sign']<=v['moving']<=n and v['exact']<=n and v['static_wrong']<=v['static_err']
    assert len(set(v['truth'] for v in t.values()))==len(set(v['edge'] for v in t.values()))==1 and t['C']['static_err']==t['P']['static_err']==0
 assert d['checks']==6*N
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_cv.py')],check=True);v=str(O/'CVC01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: common-pixel controls, box and count bookkeeping, 7 tests, 200-frame decode')
if __name__=='__main__':main()

