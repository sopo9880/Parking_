from eba_stats import calc
from pathlib import Path
import hashlib,json,subprocess,sys
P=Path(__file__).resolve().parent;OUT=P.parent/'reports/empty-bay-axis'
def main():
 d=json.loads((OUT/'measurements.json').read_bytes());assert calc(d)==json.loads((OUT/'summary.json').read_bytes());a=0
 for s in d['sites'].values():
    assert s['images']==16
    m=s['methods'];assert m['T']['raw']==m['Q']['raw'] and m['N']['reported']==m['H']['reported']==m['D']['reported']
    for z in m.values():
        assert z['reported']==sum(z[k] for k in ('phantom','occupied','round','wrong_angle','ok'))<=z['raw'] and z['ok']<=z['possible'];a+=z['wrong_angle']+z['ok']
 assert a==d['angle_checks']==4080 and d['matching_checks']==96
 for n,h in json.loads((OUT/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (OUT/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_eba.py')],check=True)
 v=str(OUT/'EBA01.mp4');stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert (stream['width'],stream['height'],int(stream['nb_read_frames']))==(960,540,200)
 subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: 96 held-out observations, 4080 angle checks, equal-budget denominators, six tests, 200-frame decode.')
if __name__=='__main__':main()
