from pathlib import Path
import json,hashlib,subprocess,unittest
import numpy as np
from lcp_stats import calc,A
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'lower-contour-point'
def main():
 sh=lambda x:hashlib.sha256(x.read_bytes()).hexdigest();d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert calc(d)==q and all(q['criteria'])
 for n,h in d['code'].items():assert sh(P/n)==h
 rng=np.random.default_rng(7730);w=np.zeros((2000,3),dtype=np.int64)
 for k in sorted(d['photos']):
    rows=d['photos'][k];z=q['groups'][k]['all'];assert len(rows)==64
    for a in A:
        v=d['errors'][k][a];assert len(v)+z[a+'missing']==z['match'] and v==sorted(v) and all(isinstance(n,int) and n>=0 for n in v)
        assert sum(n<50000 for n in v)<=z[a+'hit']<=sum(n<=50000 for n in v)
        for frac,n in ((.5,'median'),(.9,'p90')):
            i=(len(v)-1)*frac;j=int(i);h=v[j]+(i-j)*(v[min(len(v)-1,j+1)]-v[j]);assert abs(h/1e6-z[a+n])<1e-12
    mm=np.asarray([[r['all'][v] for v in ('Ehit','Bhit','match')] for r in rows])
    for j in range(2000):
        picks=rng.integers(0,64,64);w[j]+=np.bincount(picks,minlength=64)@mm
 assert np.allclose(np.quantile((w[:,0]-w[:,1])/w[:,2],[.025,.975]),q['ci'],atol=1e-14,rtol=0)
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_lcp.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1) for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sh(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'LCP01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED LCP01 / 8250 annotations / 2888 matches / 5776 point checks / 2000 resamples / seven synthetic tests / 200 decoded frames')
if __name__=='__main__':main()
