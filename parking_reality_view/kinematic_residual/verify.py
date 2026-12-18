from kr_stats import calc
from pathlib import Path
import hashlib,json,subprocess,sys
P=Path(__file__).resolve().parent;OUT=P.parent/'reports/kinematic-residual'
def main():
 d=json.loads((OUT/'measurements.json').read_bytes());assert calc(d)==json.loads((OUT/'summary.json').read_bytes());ns=0
 for s in d['scenes'].values():
    for k in 'CARKM':
        a=s[k];assert a['n']==s['queries']-s['missing'] and 0<=a['ht']<=a['turn']<=a['moving']<=a['n'] and a['ht']<=a['h']<=a['moving'] and a['e']>=0;ns+=a['n']
 assert ns==d['checks']==22255 and ns//5==d['reference_rows']==4451 and len(d['scenes'])==12 and sum(d['train'].values())==1812
 for n,h in json.loads((OUT/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (OUT/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_kr.py')],check=True);v=str(OUT/'KRF01.mp4');sd=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert (sd['width'],sd['height'],int(sd['nb_read_frames']))==(960,540,200)
 subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: 1812 development cases, 4451 reference cases, 22255 endpoint checks, six tests and full 200-frame decode.')
if __name__=='__main__':main()
