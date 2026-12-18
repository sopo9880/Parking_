from pathlib import Path
import json,subprocess,hashlib,unittest
from vpw import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/visibility-patch-warning'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json');assert q==calc(d) and d['code']==s['code']and all(hs(P/n)==v for n,v in d['code'].items())
 assert (s['setup'],s['calibration'],s['evaluation'],s['development_cells'])==(72,36,72,6912)and all(z['n']==72 for k in d['counts'].values()for z in k.values())
 for a in 'FL':
    for k,z in d['counts'][a].items():assert z['tp']+z['fn']==(0 if k in 'CD'else 864) and z['clear']+z['tp']+z['fn']==72*192 and z['inside_warn']<=z['inside']and z['outer_warn']<=z['outer']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_vpw.py')).wasSuccessful()
 zz={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(zz)=={f.name for f in O.iterdir()if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in zz.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'VPW01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED VPW01 / 6 evaluation cameras, 72 photos, 5 conditions, 2 warnings / dual component checks / 10 tests / 200 frames')
if __name__=='__main__':main()

