from vgt_stats import OUT,calc
from pathlib import Path
import json,sys,subprocess,hashlib
def main():
    d=json.loads((OUT/'measurements.json').read_bytes());assert calc(d)==json.loads((OUT/'summary.json').read_bytes());assert d['mismatches']==0 and d['budget_checks']==sum(g['stages'][2] for g in d['groups'].values()) and d['truth_graphs']==sum(g['scored'] for g in d['groups'].values())
    for g in d['groups'].values():
        m=g['methods'];assert m['Q']['full']==m['U']['full']
        for k,v in m.items():assert v['empty']+v['occupied']+v['phantom']==v['reports']<=v['full'] and v['empty']<=g['empty_truth']
        assert m['U']['reports']<=m['V']['reports']<=m['T']['reports']<=m['B']['reports']
    assert d['history_graphs']==sum(g['stages'][1] for g in d['groups'].values())
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_vgt.py'))],check=True)
    v=OUT/'VGT01.mp4';r=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',str(v)]))['streams'][0];assert (r['width'],r['height'],int(r['nb_read_frames']))==(960,540,200)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(v),'-f','null','-'],check=True)
    for row in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=row.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: time-split study summaries, matched budgets, six tests, full synthetic presentation.')
if __name__=='__main__':main()

