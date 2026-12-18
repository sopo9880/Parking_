import sys,json,subprocess,hashlib
from pathlib import Path
from sl_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/stable-landmark'
def main():
 d=json.loads((O/'measurements.json').read_bytes());assert calc(d)==json.loads((O/'summary.json').read_bytes()) and sum(d['sample'].values())==184 and sum(v[0] for v in d['setup'].values())==128
 for g,arms in d['by'].items():
    for a,ms in arms.items():
        for k,z in ms.items():assert 0<=z['ok']<=z['ans']<=z['count']==(5 if a=='eq' else d['sample'][g])
 assert all(0<=v[1]<=16 for v in d['setup'].values())
 for n,h in json.loads((O/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_landmark.py')],check=True);v=str(O/'SLK01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: both public sources, held-out results, six geometry tests, 200-frame decode.')
if __name__=='__main__':main()

