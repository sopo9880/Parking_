import json,hashlib,subprocess,sys
from pathlib import Path
from hs_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/zoom-hotspot'
def main():
 d=json.loads((O/'measurements.json').read_bytes());r=json.loads((O/'summary.json').read_bytes());assert calc(d)==r and len(r['by'])==3 and sum(x[1] for x in d['agree'].values())==173
 for g,m in d['by'].items():
    z=m['H'];assert z['n']+d['missing'][g]==d['agree'][g][1]
    for k,v in m.items():assert v['truth']==z['truth'] and v['n']==z['n'] and v['tp']<=min(v['add'],v['truth']-v['hits'],m['O']['tp'])
 assert d['options']==sum(x['H']['n'] for x in d['by'].values())*4
 for n,h in json.loads((O/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_hot.py')],check=True);v=str(O/'HSR01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: public coverage + policies + oracle + six tests + 200-frame decode')
if __name__=='__main__':main()

