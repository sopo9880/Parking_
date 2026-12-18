from pathlib import Path
import hashlib,json,subprocess,sys
from wstats import summary,OUT
def main():
    z=json.loads((OUT/'counts.json').read_bytes());assert summary(z)==json.loads((OUT/'summary.json').read_bytes())
    c=[v['counts'] for v in z['cameras'].values()];assert sum(a['selected'] for a in c)==232;n=sum(a['frames'] for a in c)
    assert z['audit']=={'histograms':4*n,'matchings':3*n,'method_frames':6*n}
    for a in c:assert all(0<=a.get(k+'_tp',0)<=min(a[k+'_new'],a['truth']-a['H_tp']) for k in ('W','R'))
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_witness.py'))],check=True)
    p=OUT/'ZWC01.mp4';v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(p)]))['streams'][0];assert (int(v['nb_read_frames']),v['width'],v['height'])==(240,860,480)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(p),'-f','null','-'],check=True)
    for l in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: public grid and object ledgers, six tests, all video frames.')
if __name__=='__main__':main()
