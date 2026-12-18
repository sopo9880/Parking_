from pathlib import Path
import subprocess,json,hashlib,sys
from stats import summary,OUT
def check():
    d=json.loads((OUT/'measurements.json').read_bytes());v=summary(d);assert v==json.loads((OUT/'summary.json').read_bytes())
    assert d['unique']==120 and d['total_output']==2700 and d['quantiles_crosschecked']==36
    for a in d['distribution'].values():
        for b in a.values():
            for x in b.values():assert len(x)==150 and sorted(x)==x
    assert len(d['bootstrap_gain'])==2 and d['bootstrap_gain'][0]<=d['bootstrap_gain'][1]
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_irb.py'))],check=True)
    vid=OUT/'IRB01.mp4';s=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(vid)]))['streams'][0];assert (int(s['nb_read_frames']),s['width'],s['height'])==(240,830,450)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(vid),'-f','null','-'],check=True)
    for l in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: six criteria recomputed, sample sizes, tests and full 240-frame decode.')
if __name__=='__main__':check()
