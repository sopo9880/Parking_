from pathlib import Path
import json,subprocess,hashlib,unittest
from membership import verdict
P=Path(__file__).resolve().parent;O=P.parent/'reports/union-instance-recovery'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();d=rd('measurements.json');s=d['sets'];assert rd('summary.json')['criteria']==verdict(d)and all(hs(P/n)==h for n,h in d['code'].items())
 assert s['field']['frames']==72 and s['field']['packets']==24 and s['public']['frames']==s['public']['packets']==94
 for q in s.values():
    assert q['K_exact_frames']==q['R_exact_frames']==q['frames']and q['K_exact']==q['R_exact']==q['K_nonempty']and q['R_fn']==q['K_fn']==q['R_fp']==q['K_fp']==0
    for k in 'KCEXR':
       assert 0<=q[k+'_exact']<=q[k+'_high']<=q[k+'_nonempty']<=q['objects']and q[k+'_tp']+q[k+'_fn']==q['K_tp']
    assert q['X_fn']==0 and q['E_fn']>=q['extra_owners']>=q['multi_pixels'] and q['H_bytes']<=min(q['K_bytes'],q['R_bytes'])+q['frames']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_membership.py')).wasSuccessful()
 zz={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(zz)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in zz.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'UIR01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED UIR01 / 94 public and 72 archived panels / membership and integer byte conservation / 11 tests / 200 frames')
if __name__=='__main__':main()
