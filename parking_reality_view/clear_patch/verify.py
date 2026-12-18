import sys,json,hashlib,subprocess
from pathlib import Path
from vf_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/clear-patch'
def main():
 d=json.loads((O/'measurements.json').read_bytes());assert calc(d)==json.loads((O/'summary.json').read_bytes()) and d['checks']==(184-sum(d['missing_labels'].values()))*96 and d['polygons']>500
 for g,ms in d['by'].items():
    den=ms['H']['rows'];assert den+d['excluded'][g]==(64 if g=='ufpr05' else 15)*16
    for k,v in ms.items():assert v['rows']==den and v['yes']==v['bad']+v['plain']+v['good'] and (v['yes']==den or k=='R' and v['yes']<=den)
 for n,h in json.loads((O/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_clear.py')],check=True);v=str(O/'VFL01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: native outline accounting, 6 unit tests, 200-frame synthetic demo.')
if __name__=='__main__':main()

