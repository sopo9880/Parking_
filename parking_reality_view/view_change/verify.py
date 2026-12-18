from pathlib import Path
from summarize import summary,OUT
import hashlib,json,subprocess,sys
def main():
 v=summary(json.loads((OUT/'counts.json').read_bytes()));assert v==json.loads((OUT/'summary.json').read_bytes())
 for k in ['dev','CNR','NDIS']:
    for a in 'OSGB':
        for n,r in v[k][a].items():assert 0<=r[2]<=r[5]<=r[1]<=r[0] and 0<=r[3]<=r[1]
 subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_vc.py'))],check=True)
 p=OUT/'VC01.mp4';a=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(p)]))['streams'][0];assert (int(a['nb_read_frames']),a['width'],a['height'])==(240,830,450)
 subprocess.run(['ffmpeg','-loglevel','error','-xerror','-i',str(p),'-f','null','-'],check=True)
 for l in (OUT/'sha256sums.txt').read_text().splitlines():
    h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
 print('OK: all aggregate numbers, 6 tests, 240 decoded frames.')
if __name__=='__main__':main()

