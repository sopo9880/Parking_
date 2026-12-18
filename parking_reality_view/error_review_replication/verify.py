from pathlib import Path
import math,json,hashlib,subprocess,unittest
from err_stats import calc,p95
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'error-review-replication'
def main():
 sh=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();load=lambda n:json.loads((O/n).read_bytes());d=load('measurements.json');q=load('summary.json');s=load('seal.json');src=load('fit.json')
 assert q==calc(d) and q['criteria']==[True,False,False,False,False,True] and s['fit']==sh(O/'fit.json') and s['photos']==288 and s['code']==src['code'] and all(sh(P/n)==h for n,h in s['code'].items())
 assert src['source']['pooled']['n']==1936 and src['source']['pooled']['errors']==87
 assert sum(v['F']['n'] for v in d['groups'].values())==5636 and sum(v['F']['errors'] for v in d['groups'].values())==238 and sum(v['F']['budget'] for v in d['groups'].values())==569
 for name,r in d['groups'].items():
    for v in r.values():
       a=v['proof'];assert sum(x[2]for x in a)==v['errors'] and v['budget']==math.ceil(v['n']*.1) and abs(v['ap']-sum(d0*c/rank for rank,c,d0 in a)/v['errors'])<1e-12
 for a,b in d['burden'].items():
    seq=sorted(int(k) for k,v in b.items() for _ in range(v));assert len(seq)==285 and sum(seq)==569 and seq[math.ceil(len(seq)*.95)-1]==q['p95'][a]
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_err.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sh(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'ERR01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED ERR01 / 288 GPU frames / 285 annotated / 5636 detections / 36 AP audits / 7 tests / 200 frames')
if __name__=='__main__':main()
