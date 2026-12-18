from pathlib import Path
import json,hashlib,unittest,subprocess
from size import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/handoff-relative-size'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json')
 assert all(hs(P/n)==v for n,v in s['code'].items())and len(s['fit_n'])==8 and min(s['fit_n'].values())>=32 and q==summarize(d['rows']);assert len(d['rows'])==4
 for k,z in d['rows'].items():
  for a,r in z.items():
   h={int(i):n for i,n in r['hist'].items()};assert sum(h.values())==r['positive']and all(sum(n for i,n in h.items()if i<=v)==r['top'+str(v)] for v in (1,5,10));assert all(r[v]==z['T'][v]for v in ('answers','n','positive','pairs'))
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'HRS01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED HRS01 / four real-camera triads, five frozen ranks / 9 tests / 200 frames')
if __name__=='__main__':main()
