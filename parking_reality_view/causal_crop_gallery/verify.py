from pathlib import Path
import json,hashlib,unittest,subprocess
from gallery import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/causal-crop-gallery'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json')
 assert all(hs(P/n)==v for n,v in s['code'].items())and len(d['rows'])==12 and s['representative_checks']==d['source_groups']==571 and d['unique_labels']==213 and s['min_cos']>1-1e-6 and s['frames']>=571 and aggregate(d['rows'])==q
 for k,ws in d['rows'].items():
  last=0
  for w in WINDOWS:
   z=ws[str(w)]
   for a,r in z.items():
    assert r['prior']+r['future_only']+r['too_old']+r['absent']==r['n'] and r['prior']+r['too_old']==r['any_prior'] and r['in_camera']==r['n']-r['absent'] and r['ans']==r['top1']+r['wrong_no_prior']+r['wrong_with_prior'];assert r['top1']<=r['top5']<=r['prior']<=r['ans']<=r['n'];assert r['prior']==z['C']['prior']and r['pairs']==z['C']['pairs']
   assert z['C']['prior']>=last;last=z['C']['prior']
  assert ws['600']['C']['too_old']==0
 assert q['total']['90']['C']['in_camera']==1116 and q['total']['90']['C']['n']==1713
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'CCG01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED CCG01 / 5 strictly past windows, 12 camera pairs / 9 tests / 200 frames')
if __name__=='__main__':main()
