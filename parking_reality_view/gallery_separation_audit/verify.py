from pathlib import Path
import json,hashlib,subprocess,unittest
from control import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/gallery-separation-audit'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');z=rd('archive_audit.json');rows=rd('measurements.json');q=rd('summary.json')
 assert all(hs(P/n)==v for n,v in s['code'].items())and s['audit']==hs(O/'archive_audit.json')and s['query']==1171 and s['gallery']==23225 and aggregate(rows)==q
 for v in z.values():assert v['sha_equal']==v['sha_sample']<=12 and v['sha_equal']>0 and v['matching_pairs']>=v['matching_fingerprint_queries']and v['bytes_read']<=v['sha_sample']*220000
 for z in rows.values():
  for a,r in z.items():
   assert 0<=r['top1']<=r['top5']<=r['eligible']<=r['n']and r['top5']<=r['answered']and r['same_camera_true1']<=r['same_camera_at1']<=r['answered']
   if a in 'XY':assert r['same_camera_at1']==r['fingerprint_at1']==0
   if a in 'BW':assert r['fingerprint_at1']==0
  assert z['X']['options']==z['Y']['options']and z['W']['options']<=z['B']['options']<=z['A']['options']
 assert all(q[a]['n']==1171 for a in ARMS)and q['A']['options']==1171*23225
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 h={n:v for v,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(h)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==v for n,v in h.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'GSA01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED GSA01 / 1171 queries, full official test gallery, 6 controls / 9 tests / 200 frames')
if __name__=='__main__':main()
