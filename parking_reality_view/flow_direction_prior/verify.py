from fd_stats import calc
from pathlib import Path
import json,hashlib,subprocess,sys
P=Path(__file__).resolve().parent;OUT=P.parent/'reports/flow-direction-prior'
def main():
 d=json.loads((OUT/'measurements.json').read_bytes());assert calc(d)==json.loads((OUT/'summary.json').read_bytes());end=angs=0
 for v in d['scenes'].values():
    assert v['predictions']==v['C']['n']+v['no_future'] and 0<=v['supported']<=v['C']['n']
    for k in 'CAFM':
        a=v[k];assert 0<=a['ht']<=a['turn']<=a['moving']<=a['n'] and a['ht']<=a['h']<=a['moving'] and a['e']>=0;assert all(a[x]==v['C'][x] for x in ('turn','n','moving'));end+=a['n'];angs+=a['moving']
 assert end==d['endpoint_checks'] and angs==d['angle_checks'] and len(d['scenes'])==12
 for n,h in json.loads((OUT/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (OUT/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_flow.py')],check=True);v=str(OUT/'FDP01.mp4');stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert (stream['width'],stream['height'],int(stream['nb_read_frames']))==(960,540,200)
 subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: 12 clips, strict temporal separation and seven synthetic tests; endpoint/angle counts and full demo verified.')
if __name__=='__main__':main()
