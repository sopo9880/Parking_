from pathlib import Path
import json,hashlib,subprocess,sys
from stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/micro-alignment'
def main():
 d=json.loads((O/'measurements.json').read_bytes());assert calc(d)==json.loads((O/'summary.json').read_bytes());assert d['checked']>=1000
 for g,z in d['sim'].items():
    n=z['n'];assert n==(112 if g=='train' else 30)
    for a,ms in z['tab'].items():
        assert ms['P']['yes']==ms['Z']['yes']==n
        for k,v in ms.items():assert v['shift_hit']<=v['yes']<=n and v['tp']+v['tn']==v['correct_tiles']<=4*v['yes'];assert v['tp']<=2*n and v['tn']<=2*n
        if a=='L':assert all(v['shift_hit']==v['correct_tiles']==0 for v in ms.values())
 for c,v in d['natural'].items():assert v['n']==30 and 0<=v['V_delta']<=v['V_both']<=30 and v['P_delta']<=v['P_both']==30
 assert len(d['natural'])==5
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for row in (O/'sha256sums.txt').read_text().splitlines():
    h,n=row.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_align.py')],check=True);subprocess.run([sys.executable,'-B',str(P/'inspect_pair.py'),'--help'],check=True,stdout=subprocess.DEVNULL);v=str(O/'MJA01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: validity, direction, image agreement, 7 tests, 200 decoded frames')
if __name__=='__main__':main()

