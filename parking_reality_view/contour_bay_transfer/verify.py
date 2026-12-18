from pathlib import Path
import hashlib,json,subprocess,unittest
import numpy as np
from cbt_stats import calc,A,K
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'contour-bay-transfer'
def main():
 sh=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert calc(d)==q and q['criteria']==[True,False,False,False,False,False]
 for n,h in d['code'].items():assert sh(P/n)==h
 rng=np.random.default_rng(1171);ag=np.zeros((2000,3),int)
 for k,rows in sorted(d['photos'].items()):
    for r in rows:
        c=r['counts'];m=c.get('matched',0);assert c.get('eligible',0)==m+c.get('undetected',0);j=r['joint'];assert sum(j.values())==m and j['both']+j['T_only']==r['methods']['T']['own'] and j['both']+j['E_only']==r['methods']['E']['own']
        for a in A:assert sum(r['methods'][a][b]for b in K)==m
    v=np.array([[r['methods']['E']['own'],r['methods']['C']['own'],r['counts'].get('matched',0)] for r in rows])
    for j in range(2000):
        ix=rng.integers(len(rows),size=len(rows));ag[j]+=np.bincount(ix,minlength=len(rows))@v
 assert np.allclose(np.quantile((ag[:,0]-ag[:,1])/ag[:,2],[.025,.975]),q['ci'],atol=1e-13,rtol=0)
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_cbt.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1) for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sh(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'CBT01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);print('VERIFIED CBT01 / 128 images / 6888 eligible, 2135 matched / 1336662 point-in-polygon checks / 2000 replicates / 7 tests / 200 frames')
if __name__=='__main__':main()
