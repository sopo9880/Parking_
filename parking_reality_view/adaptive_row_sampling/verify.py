from pathlib import Path
import json,hashlib,unittest,subprocess,math
from warp import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/adaptive-row-sampling'
def main():
 rd=lambda f:json.loads((O/f).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();rs=rd('measurements.json');s=rd('seal.json');z=rd('summary.json');assert z==summary(rs)and len(rs)==s['photos']and all(hs(P/n)==h for n,h in s['code'].items())
 assert sum(v['evaluation_days']for v in s['sites'].values())==s['photos'];assert sum(len(set([0.,float(np.log(3)),v['beta'],-v['beta']]))*v['evaluation_days'] for v in s['sites'].values())==s['passes']
 for i in rs:
  y=i['arms']['Y']
  for a,v in i['arms'].items():
   assert 0<=v['small50']<=v['small_truth']<=v['truth'] and v['m75']<=v['m50']<=min(v['truth'],v['pred']) and v['b50']<=min(v['pred'],v['truth'])
   assert y['m50']+v['gained']-v['lost']==v['m50'] and y['small50']+v['gained_small']-v['lost_small']==v['small50']and v['lost_large']+v['lost_small']==v['lost']and v['count_error']==abs(v['truth']-v['pred'])
 for k,v in s['sites'].items():
  b=v['beta'];assert v['calibration_days']==8 and abs(b)<=math.log(4)+1e-12
  for q in [0.,b,-b,math.log(3)]:
   for y in np.linspace(0,1,1001):
    integral=y if abs(q)<1e-10 else (1-math.exp(-q*y))/(1-math.exp(-q));assert abs(integral-forward(y,q))<1e-10 and abs(inverse(integral,q)-y)<1e-10
 for a in 'YTAR':
  for n,value in z['totals']['all'][a].items():assert sum(r['arms'][a].get(n,0)for r in rs)==value
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 items={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(items)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in items.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'ARS01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);print('VERIFIED ARS01 / independent row integral, hit-set conservation / 9 tests / 200 frames')
if __name__=='__main__':main()
