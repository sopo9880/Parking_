from pathlib import Path
import json,hashlib,subprocess,sys
from qstats import evaluate,OUT
def main():
    d=json.loads((OUT/'measurements.json').read_bytes());assert evaluate(d)==json.loads((OUT/'summary.json').read_bytes())
    assert d['report_checks']==1152 and d['quantile_checks']==8
    count=0
    for m in d['rates'].values():
        for k,a in m.items():
            c=a['counts'];assert c['asked']==144 and c['offered']==480 and c['done']+c['dropped']==480
            assert c['done']==len(a['latency'])==sum(a['processed_per_camera']) and 0<=c['yes']<=144 and c.get('common_polls',0)<=c.get('scored_polls',0)
            count+=c['done']
    assert count==d['policy_decisions']
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_queue.py'))],check=True)
    p=OUT/'AMQ01.mp4';z=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(p)]))['streams'][0];assert (int(z['nb_read_frames']),z['width'],z['height'])==(240,850,460)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(p),'-f','null','-'],check=True)
    for l in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: 32 trials, 1,152 freshness polls, service/drop audit, tests and complete demo.')
if __name__=='__main__':main()
