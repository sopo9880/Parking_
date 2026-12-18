from pathlib import Path
import json,hashlib,subprocess,sys
from fstats import summary,OUT
def main():
    z=json.loads((OUT/'counts.json').read_bytes());s=summary(z);assert s==json.loads((OUT/'summary.json').read_bytes())
    assert len(z['cameras'])==5 and z['state_checks']==14400 and z['static_identical']==3
    for m in s['methods'].values():
        for arm,a in m['tables'].items():
            assert a['blocks']==75 and a['samples']==900 and a['warm_n']==750
            if arm in 'EJ':assert a['eligible_n']==300 and a['recover_n']==225 and sum(v for k,v in a.items() if k.startswith('first_'))==75
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_fresh.py'))],check=True)
    v=OUT/'FRZ01.mp4';r=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(v)]))['streams'][0];assert (int(r['nb_read_frames']),r['width'],r['height'])==(240,850,440)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(v),'-f','null','-'],check=True)
    for l in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: clean / held / resumed samples, test suite and 240 decoded frames.')
if __name__=='__main__':main()
