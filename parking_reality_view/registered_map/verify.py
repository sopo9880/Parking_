from stats import OUT,summarize
from pathlib import Path
import subprocess,sys,json,hashlib
def main():
    d=json.loads((OUT/'measurements.json').read_bytes());s=summarize(d);assert s==json.loads((OUT/'summary.json').read_bytes())
    alln=0;edges=0
    for tab in d['cameras'].values():
        for mode,group in tab.items():
            for k,z in group.items():
                assert 0<=z['approved']<=z['offered']==16 and z['tp']<=min(z['pred'],z['truth']) and z['tp']-group['I']['tp']==z['gain']-z['loss'];alln+=z['scored'];edges+=z['tp']
            assert group['WF']['approved']==group['I']['approved']==16
            if mode=='broken':assert sum(a['scored'] for a in group.values())==0
    assert len(d['cameras'])==6 and d['assign_checks']==alln and d['edges']==edges
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_warp.py'))],check=True)
    p=OUT/'RGM01.mp4';r=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',str(p)]))['streams'][0];assert (r['width'],r['height'],int(r['nb_read_frames']))==(960,540,200)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(p),'-f','null','-'],check=True)
    for row in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=row.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: six camera layout transfers, original/controlled modes, gain/loss, six tests and full 200-frame demo')
if __name__=='__main__':main()

