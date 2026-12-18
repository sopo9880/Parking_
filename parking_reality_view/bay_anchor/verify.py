import json,hashlib,subprocess,sys
from pathlib import Path
from astats import summary,OUT
def run():
    d=json.loads((OUT/'counts.json').read_bytes());s=summary(d);assert s==json.loads((OUT/'summary.json').read_bytes())
    assert len(d['cameras'])==10;assert sum(z['counts']['frame']+z['counts'].get('missing_frame',0) for z in d['cameras'].values())==384
    for z in d['cameras'].values():
        c=z['counts'];assert c['occupied']==sum(c.get(k,0) for k in ('eligible','invalid','ambiguous_id','missing_car','roi_car','roi_spot'))
        for k,a in z['methods'].items():assert 0<=a['uc']<=a['any']<=c['matched'] and min(a['median_bounds'])>=0
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_anchor.py'))],check=True)
    p=OUT/'APX01.mp4';v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(p)]))['streams'][0];assert (int(v['nb_read_frames']),v['width'],v['height'])==(240,830,450)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(p),'-f','null','-'],check=True)
    for l in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: occupied target ledger, indices, macro results, six tests, full 240-frame decode.')
if __name__=='__main__':run()

