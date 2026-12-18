from pathlib import Path
import json,hashlib,subprocess,sys
from stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/burst-focus'
def main():
 d=json.loads((O/'measurements.json').read_bytes());assert calc(d)==json.loads((O/'summary.json').read_bytes());assert d['checked']>=300
 for g,z in d['groups'].items():
    n=z['n'];assert n==(112 if g=='train' else 30);assert z['control_mismatch']==0
    for a,ms in z['tab'].items():
        for k,q in ms.items():assert sum(q.values())==4*n and q['tp']+q['fp']<=2*n and q['tp']+q['fn']==(0 if a=='N' else 2*n)
        assert 0<=z['nonpositive'][a]<=4*n
    assert z['tab']['F']['C']==z['tab']['F']['S'];assert z['tab']['O']['A']==z['tab']['O']['C']==z['tab']['O']['S']
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_burst.py')],check=True);subprocess.run([sys.executable,'-B',str(P/'inspect_pair.py'),'--help'],check=True,stdout=subprocess.DEVNULL);v=str(O/'TFO01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: exposure controls, closure, public CLI, 7 tests, 200 decoded frames')
if __name__=='__main__':main()

