import json,hashlib,sys,subprocess
from pathlib import Path
from of_stats import calc
P=Path(__file__).resolve().parent;OUT=P.parent/'reports/open-forecast-coverage'
def main():
 d=json.loads((OUT/'measurements.json').read_bytes());assert calc(d)==json.loads((OUT/'summary.json').read_bytes());e=0
 for g in d['scenes'].values():
    assert all(g['N'][m]==g['S'][m] for m in ('moving','slow'))
    for a in g.values():
        for k in 'KUJM':
            v=a[k];assert v['hits']+v['over5']==v['moving_proposed'] and v['moving_proposed']+v['slow']==v['reports']==v['raw']-v['unknown'] and v['moving_proposed']+v['seen_not_proposed']==a['seen_moving']<=a['moving'];e+=v['reports']
        assert a['K']['raw']<=a['U']['raw']==a['J']['raw']==a['M']['raw']
 assert e==d['endpoint_checks'] and d['coverage_checks']==12*2*4
 for n,h in json.loads((OUT/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (OUT/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_open.py')],check=True);v=str(OUT/'OFC01.mp4');sd=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert (sd['width'],sd['height'],int(sd['nb_read_frames']))==(960,540,200)
 subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: complete-reference accounting, 96 decompositions, clip bootstrap, six tests and full 200-frame video.')
if __name__=='__main__':main()
