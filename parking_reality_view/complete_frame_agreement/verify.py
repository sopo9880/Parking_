from pathlib import Path
import json,hashlib,subprocess,unittest,math
from core import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/complete-frame-agreement'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json')
 assert all(hs(P/n)==v for n,v in s['code'].items())and sum(r['A']['planned']for r in d.values())==s['n']==1818
 calc=summarize(d);assert set(calc.pop('heldout_groups'))==set(q.pop('heldout_groups'))and calc==q
 for g,t in d.items():
  for k,r in t.items():
   assert r['known']+r['missing']==r['planned']and r['fn50']==r['truth']-r['hit50']and r['fp50']==r['pred']-r['hit50']and r['joint75']<=r['joint50']<=r['count_exact']<=r['known'];assert r['identical_miss']<=r['fn50']
  assert t['F']['planned']<=t['C']['planned']<=t['A']['planned']and t['B']['planned']==t['R']['planned']==t['G']['planned']==math.ceil(.20*t['A']['planned'])
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'CFA01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED CFA01 / 1818 frozen public images, 1805 labeled / exhaustive 3x3 match graphs / 9 tests / 200 frames')
if __name__=='__main__':main()
