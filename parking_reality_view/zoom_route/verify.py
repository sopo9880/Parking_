import json,hashlib,subprocess,sys
from pathlib import Path
from zr_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/zoom-route'
def main():
 d=json.loads((O/'measurements.json').read_bytes());r=json.loads((O/'summary.json').read_bytes());assert calc(d)==r and len(r['by'])==5
 for g,m in d['by'].items():
    z=m['H']
    for k,v in m.items():assert v['truth']==z['truth'] and v['hits']==z['hits'] and 0<=v['tp']<=min(v['add'],v['truth']-v['hits']) and v['n']==z['n']
 assert 232<=d['unique']<=232*4 and sum(x['H']['n'] for x in d['by'].values())+sum(d['missing'].values())==232;assert d['checks']==sum(x['H']['n'] for x in d['by'].values())*6
 for n,h in json.loads((O/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_route.py')],check=True);v=str(O/'ZRO01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: native detector crop accounting, six tests and full demo decode.')
if __name__=='__main__':main()

