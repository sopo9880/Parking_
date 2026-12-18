import sys,json,subprocess,hashlib
from pathlib import Path
from ep_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/edge-profile-shift'
def main():
 d=json.loads((O/'measurements.json').read_bytes());assert calc(d)==json.loads((O/'summary.json').read_bytes()) and sum(d['size_counts'].values())==104 and d['distance_checks']>2000
 for s,arms in d['by'].items():
    for a,ms in arms.items():
        for k,z in ms.items():assert 0<=z['ok']<=z['ans']<=z['count']==(64 if s=='CNR' else 40)
        assert ms['G']['ok']<=ms['D']['ok']
 for n,h in json.loads((O/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_edge.py')],check=True);v=str(O/'EPS01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert (j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: counts, payloads, six checks, public seal, 200-frame decode.')
if __name__=='__main__':main()

