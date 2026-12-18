from pathlib import Path
import json,hashlib,unittest,subprocess
from appearance import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/crossview-colour-signature'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json')
 assert all(hs(P/n)==v for n,v in s['code'].items())and s['all_query_crops']==1171 and s['bytes_received']<40_000_000 and s['development']+s['evaluation']==s['selected']and s['evaluation']==sum(d['per_camera'].values())and len(d['rows'])==12
 assert sumup(d['rows'])==q
 for k,z in d['rows'].items():
  a,b=k.split('>');n=d['per_camera'][a];g=d['per_camera'][b]
  for r in z.values():
   h={int(i):v for i,v in r['hist'].items()};assert r['n']==n and r['pairs']==n*g and sum(h.values())==r['positive']and abs(r['random5']-min(5,g)*r['positive']/g)<1e-9;assert max(h,default=0)<=g
   assert all(sum(v for i,v in h.items()if i<=c)==r['top'+str(c)]for c in (1,5,10))
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'CCS01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED CCS01 / 12 directed camera pairs / 9 tests / 200 frames')
if __name__=='__main__':main()
