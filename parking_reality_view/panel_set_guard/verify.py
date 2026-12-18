from pathlib import Path
import json,hashlib,subprocess,sys
from pg_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/panel-set-guard'
def main():
 d=json.loads((O/'measurements.json').read_bytes());s=json.loads((O/'summary.json').read_bytes());assert calc(d['by'])==s and d['checks']==1984;assert set(d)=={'by','checks','code'}
 for a,b in d['by'].items():
    for k,x in b.items():
        assert x['n']==124 and 0<=x['wrong']<=x['answered']<=372 and 0<=x['alltrue']<=x['atleast']<=x['n'];assert x['outside']<=x['wrong'] and x['absent']<=x['wrong']
        if k in 'FGE':assert x['double']==0
        if k=='F':assert x['answered']==372
        if a!='U':assert x['outside']==0
    assert b['G']['answered']<=b['L']['answered'] and b['G']['answered']<=b['E']['answered']
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_policy.py')],check=True);v=str(O/'PSG01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: aggregate-only 496 packets x 4 policies, 6 tests and full video decode')
if __name__=='__main__':main()

