from pathlib import Path
import json,hashlib,subprocess,sys
from vstats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/viewport-change'
def main():
 d=json.loads((O/'measurements.json').read_bytes());assert calc(d)==json.loads((O/'summary.json').read_bytes());assert d['checks']>300 and len(d['camera'])==8 and d['unique']>100
 for g,z in d['camera'].items():
    for a,t in z.items():
        n=t['F']['n'];assert n+d['skip'][g]+d['missing'][g][a]==10
        for k,v in t.items():assert v['n']==n and 0<=v['exact']<=v['yes']<=n and v['sign']<=v['moving']<=n and v['wrong_nonzero']<=v['yes']-v['exact']
        for k in 'FKO':assert t[k]['yes']==n
        if a=='S':assert all(q['moving']==q['sign']==0 for q in t.values())
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_view.py')],check=True);v=str(O/'VCD01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: camera/time exclusions, signed count closure, 7 tests and 200-frame decode')
if __name__=='__main__':main()

