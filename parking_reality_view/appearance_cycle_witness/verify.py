from pathlib import Path
import json,hashlib,unittest,subprocess
from cycle import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/appearance-cycle-witness'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json')
 assert all(hs(P/n)==v for n,v in s['code'].items())and s['groups']==len(d['rows'])==24 and aggregate(d['rows'])==q
 for k,z in d['rows'].items():
  rr=d['rows'][k[2]+'>'+k[0]+'|'+k[4]];assert rr['U']['answered']==z['U']['answered']==z['P']['answered'] and rr['U']['hit']==z['U']['hit']
  for a,r in z.items():
   assert r['answered']==r['hit']+r['wrong_absent']+r['wrong_present']and r['triple_hit']<=r['hit']<=r['positive']<=r['n'] and r['hit_without_witness']<=r['hit']-r['triple_hit']
  for field in ('answered','hit','triple_hit'):assert z['U'][field]<=z['T'][field]<=z['M'][field]<=z['A'][field]
 assert q['total']['A']['n']==3426 and q['total']['A']['hit']==2*128 and q['total']['U']['answered']%6==0
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'ACW01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED ACW01 / 24 ordered three-camera combinations / 8 tests / 200 frames')
if __name__=='__main__':main()
