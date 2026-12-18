from pathlib import Path
import json,sys,subprocess,hashlib
from result import OUT,summ
def main():
    d=json.loads((OUT/'measurements.json').read_bytes());s=json.loads((OUT/'summary.json').read_bytes());assert summ(d)==s
    assert d['assign_checks']==24 and len(d['groups'])==6 and sum(d['train_images'].values())==40
    observed=0
    for g in d['groups'].values():
        assert g['selected']==16 and 0<g['labelled_frames']<=16 and 0<=g['never']<=g['stable']<=g['reference']
        for a in g['methods'].values():
            assert a['truth']==g['reference'] and a['never']==g['never'] and 0<=a['never_tp']<=min(a['never'],a['tp']) and 0<=a['tp']<=min(a['truth'],a['pred']);observed+=a['tp']
    assert d['observed_checks']==observed
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_bay.py'))],check=True)
    v=OUT/'BLH01.mp4';st=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',str(v)]))['streams'][0];assert (st['width'],st['height'],int(st['nb_read_frames']))==(960,540,200)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(v),'-f','null','-'],check=True)
    for line in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=line.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: six layouts, 24 independent assignments, seven tests, and 200-frame synthetic demo')
if __name__=='__main__':main()

