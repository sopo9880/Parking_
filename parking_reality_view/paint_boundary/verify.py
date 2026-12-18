import json,sys,subprocess,hashlib
from pathlib import Path
from paintstats import summary,OUT
def run():
    d=json.loads((OUT/'counts.json').read_bytes());s=summary(d);assert s==json.loads((OUT/'summary.json').read_bytes());assert d['two_distance_checks']==8*sum(v['frames'] for v in d['cameras'].values())
    for g,v in d['cameras'].items():
        assert v['frames']+v['missing']==8 and 1<=v['distinct_reference_maps']<=v['frames']
        den=None
        for k,(n,h,t,j) in v['methods'].items():
            assert 0<=h<=n and 0<=j<=t
            if den is not None:assert t==den
            den=t
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_surface.py'))],check=True)
    f=OUT/'PBL01.mp4';v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(f)]))['streams'][0];assert (int(v['nb_read_frames']),v['width'],v['height'])==(240,830,450)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(f),'-f','null','-'],check=True)
    for l in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: per-camera precision/recall, macro gates, six tests and full 240-frame decode.')
if __name__=='__main__':run()

