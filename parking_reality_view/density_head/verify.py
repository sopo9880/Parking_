from pathlib import Path
import json,sys,subprocess,hashlib
from result_math import summary,OUT
def check():
    d=json.loads((OUT/'counts.json').read_bytes());assert summary(d)==json.loads((OUT/'summary.json').read_bytes())
    assert len(d['train'])==5 and len(d['cameras'])==7 and sum(z['counts']['selected'] for z in d['cameras'].values())==352
    n=0
    for z in d['cameras'].values():
        c=z['counts'];assert c['full_cells']==c['empty']+c['occupied'];n+=c['frames']
        for v in z['methods'].values():assert v['n_cell']==v['n_frame']==v['n_bias']==c['frames']
    assert d['audit']==dict(histograms=2*n,method_frames=4*n,roi_cells=144*n)
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_density.py'))],check=True)
    p=OUT/'DHM01.mp4';z=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(p)]))['streams'][0];assert (int(z['nb_read_frames']),z['width'],z['height'])==(260,870,490)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(p),'-f','null','-'],check=True)
    for l in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: 352 images in seven held-out cameras, group metrics, six tests and all 260 video frames.')
if __name__=='__main__':check()
