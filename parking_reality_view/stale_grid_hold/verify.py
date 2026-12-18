from pathlib import Path
import json,subprocess,hashlib,sys
from hstats import summarize,OUT
def main():
    d=json.loads((OUT/'counts.json').read_bytes());assert summarize(d)==json.loads((OUT/'summary.json').read_bytes())
    assert d['reference_frames']+d['missing_reference']==600
    all_checks=0
    for rv in d['cameras'].values():
        for a in rv.values():
            assert a['U']['unknown']==a['D']['unknown']==a['F']['unknown']
            for m,v in a.items():
                assert v['reported']+v['unknown']==v['cells']==v['frames']*144
                assert v['reported_wrong']+v['wrong_hidden']==v['wrong'] and 0<=v['prevented']<=v['preventable']-v['outside_alert']
                all_checks+=v['cells']
    assert all_checks==d['checked_policy_cells']
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_hold.py'))],check=True)
    p=OUT/'SGH01.mp4';r=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(p)]))['streams'][0];assert (int(r['nb_read_frames']),r['width'],r['height'])==(240,850,450)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(p),'-f','null','-'],check=True)
    for l in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: exposure / unknown / error conservation, matching coverage, tests and all 240 video frames.')
if __name__=='__main__':main()
