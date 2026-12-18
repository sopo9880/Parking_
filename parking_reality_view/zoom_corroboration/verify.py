from pathlib import Path
import json,hashlib,subprocess,sys
from hc_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/zoom-corroboration'
def main():
 d=json.loads((O/'measurements.json').read_bytes());r=json.loads((O/'summary.json').read_bytes());assert calc(d)==r and len(r['by'])==3 and d['common_raw']<=d['paired_raw']
 count=sum(x['H']['n'] for x in d['by'].values());assert count+sum(d['missing'].values())==176 and d['ncheck']==count*6
 for g,row in d['by'].items():
    a=row['A']
    for k,z in row.items():assert z['n']==a['n'] and z['truth']==a['truth'] and z['tp']<=min(z['add'],z['truth']-z['hits'])
    assert row['B']['tp']<=a['tp'] and row['Q']['tp']<=a['tp']
 for n,h in json.loads((O/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_cor.py')],check=True);v=str(O/'HXC01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: annotation denominators and matched-budget checks, 6 tests, 200-frame decode')
if __name__=='__main__':main()

