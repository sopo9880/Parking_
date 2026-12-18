from rlm_stats import OUT,calc
import json,sys,subprocess,hashlib
from pathlib import Path
def main():
    d=json.loads((OUT/'measurements.json').read_bytes());assert calc(d)==json.loads((OUT/'summary.json').read_bytes());assert d['cross_checks']==sum(z['labelled']*6 for z in d['groups'].values()) and d['gate_checks']==6
    for z in d['groups'].values():
        assert min(z['stages'])>=4 and max(z['stages'])<=8 and z['choice'] in ('O','R','U')
        for k,a in z['methods'].items():
            assert 0<=a['tp']<=min(a['truth'],a['pred']) and a['said']==a['empty']+a['occupied']+a['phantom'] and a['said']<=a['pred']
        if z['choice'] in ('O','R'):assert z['methods'][z['choice']]==z['methods']['G']==z['methods']['GR']
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_rlm.py'))],check=True)
    v=OUT/'RLM01.mp4';r=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',str(v)]))['streams'][0];assert (r['width'],r['height'],int(r['nb_read_frames']))==(960,540,200)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(v),'-f','null','-'],check=True)
    for l in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: regenerated and frozen maps, separate annotation-only audit, 6 tests, full 200-frame synthetic demo')
if __name__=='__main__':main()

