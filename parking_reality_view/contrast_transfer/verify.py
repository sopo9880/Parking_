from pathlib import Path
import collections,hashlib,json,random,subprocess,unittest
import numpy as np
from ctr_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'contrast-transfer'
def main():
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert calc(d)==q
 assert all(sha(P/n)==h for n,h in d['code'].items());assert d['checks']==1536 and q['criteria']==[True,False,False,False,False,False]
 for k,v in q['groups'].items():
    for b,t in v.items():
        m=t['m'];assert m['C']['t50']-m['O']['t50']==t['change']['recover']-t['change']['lost']
        for a,x in m.items():assert 0<=x['t75']<=x['t50']<=min(x['pred'],x['gt']) and abs(x['f50']-2*x['t50']/(x['gt']+x['pred']))<1e-12
 dates=collections.defaultdict(lambda:collections.defaultdict(lambda:np.zeros(4,dtype=int)))
 for r in d['rows']:
    v=r['m'];dates[r['ds']][r['group']]+=np.array([v['O']['t50'],v['O']['pred']+v['O']['gt'],v['C']['t50'],v['C']['pred']+v['C']['gt']])
 arr=[np.stack([v[k] for k in sorted(v)]) for _,v in sorted(dates.items())];rng=random.Random(6412);res=[]
 for i in range(2000):
    x=np.zeros(4,dtype=int)
    for a in arr:
        n=len(a);w=np.bincount([rng.randrange(n) for _ in range(n)],minlength=n);x+=w@a
    res.append(2*(x[2]/x[3]-x[0]/x[1]))
 assert np.allclose(np.quantile(res,[.025,.975]),q['ci'],rtol=0,atol=1e-13)
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_ctr.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1) for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sha(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'CTR01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED CTR01 192 frames / 1536 matches / 2000 independent resamples / 7 tests / 200 demo frames')
if __name__=='__main__':main()
