from pathlib import Path
import json,hashlib,subprocess,sys
from turn_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/turnover-evidence'
def main():
 d=json.loads((O/'measurements.json').read_bytes());r=calc(d);assert r==json.loads((O/'summary.json').read_bytes());assert len(d['cameras'])==8
 for c,s in d['cameras'].items():
    q=s['ctx'];n=q['n'];assert q['missing']+q['bad_id']+n==16 and q['checks']==6*n;assert q['zero_with_turn']<=min(q['both'],q['net_zero']) and q['truth_gross']>=q['truth_abs_net'];assert (q['truth_gross']-q['truth_abs_net'])%2==0 and (q['truth_gross']-q['truth_abs_net'])>=2*q['both'];m=s['methods'];assert all(v['gone_truth']+v['new_truth']==q['truth_gross'] for v in m.values())
    for k,v in m.items():assert v['exact']<=n and v['gone_tp']<=min(v['gone_pred'],v['gone_truth']) and v['new_tp']<=min(v['new_pred'],v['new_truth'])
    for k in 'VR':assert all(m[k][f]>=m['G'][f] for f in ('gone_tp','new_tp','gone_pred','new_pred'))
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for row in (O/'sha256sums.txt').read_text().splitlines():
    h,n=row.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_events.py')],check=True);v=str(O/'TNE01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: directional events, unknown exclusion, ID accounting, 7 tests, 200 decoded frames')
if __name__=='__main__':main()

