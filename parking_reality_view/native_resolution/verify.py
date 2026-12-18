from pathlib import Path
import json,hashlib,subprocess,sys
from summarize import summary,OUT
def run():
    d=json.loads((OUT/'counts.json').read_bytes());s=summary(d);assert s==json.loads((OUT/'summary.json').read_bytes())
    n=sum(v['frames'] for bs in d['blocks'].values() for v in bs);assert n*8==d['matches_checked'] and n*6==d['grid_checks']
    assert s['NDIS']['frames']==142 and s['day']['frames']==112 and s['night']['frames']==30
    for a in s.values():
        if 'table' not in a:continue
        for z,t in a['table'].items():
            assert t['mask_F1']==round(200*t['mask_tp']/(a['gt']+t['pred']),4)
        if a['small']:
            assert abs((a['gainL']-a['lossL'])*100/a['small']-(a['table']['N']['small_R']-a['table']['L']['small_R']))<.0002
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_nr.py'))],check=True)
    f=OUT/'NR01.mp4';v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(f)]))['streams'][0]
    assert (int(v['nb_read_frames']),v['width'],v['height'])==(240,830,450)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(f),'-f','null','-'],check=True)
    for line in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=line.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: public counts, matched contrasts, 6 tests, 240 decoded frames and digests')
if __name__=='__main__':run()

