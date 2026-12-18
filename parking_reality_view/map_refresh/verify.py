from summarize import OUT,summary
import hashlib,json,sys,subprocess
from pathlib import Path
def main():
 obj=json.loads((OUT/'counts.json').read_bytes());s=summary(obj);assert s==json.loads((OUT/'summary.json').read_bytes())
 assert obj['decodes']==sum(v['clean/F/all'][0] for v in obj['cameras'].values())*15
 for c in obj['cameras'].values():
    for k,a in c.items():
        assert a[1]<=a[0] and a[3]==192*a[0] and 0<=a[6]<=a[5] and a[2]==a[0]*(53 if '/F/' in k else 20)
 subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_mr.py'))],check=True)
 p=OUT/'MR01.mp4';v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(p)]))['streams'][0];assert (int(v['nb_read_frames']),v['width'],v['height'])==(240,880,480)
 subprocess.run(['ffmpeg','-loglevel','error','-xerror','-i',str(p),'-f','null','-'],check=True)
 for l in (OUT/'sha256sums.txt').read_text().splitlines():
    h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
 print('OK: all aggregates, wire totals, 7 tests, 240 decoded frames.')
if __name__=='__main__':main()

