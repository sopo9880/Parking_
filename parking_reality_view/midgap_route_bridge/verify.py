from pathlib import Path
import json,subprocess,hashlib,unittest,math
from routebridge import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/midgap-route-bridge'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 d=rd('measurements.json');s=rd('seal.json');q=rd('summary.json');A=d['aggregate'];assert s['code']==d['code'] and all(hs(P/n)==h for n,h in s['code'].items());assert s['development']==4 and s['evaluation']==12 and s['training']>0;assert q==summarize([A]) and d['missing_midpoint']>=0
 def count(x):return Counter({int(k):n for k,n in x.items()})
 for arm in ARMS:
    assert count(A['all'][arm])==count(A['moving'][arm])+count(A['near'][arm])
    for k in ('bent','K_supported'):assert not(count(A[k][arm])-count(A['moving'][arm]))
 for k,row in A.items():
    nn=set()
    for a,z in row.items():
       ex=sorted(v for v,n in count(z).items()for _ in range(n));N=len(ex);nn.add(N);r=q['slices'][k][a];assert N==r['n'] and sum(t<=500 for t in ex)==r['half_m'] and math.isclose(np.mean(ex)/1000,r['mae_m']) and ex[math.ceil(N*.9)-1]==r['p90_mm']
    assert len(nn)==1
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_bridge.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'MRB01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED MRB01 / expanded error multisets, quantiles, four arms / 11 tests / 200 frames')
if __name__=='__main__':main()
