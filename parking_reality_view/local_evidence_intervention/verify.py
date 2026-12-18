from pathlib import Path
import json,hashlib,subprocess,unittest
from lei_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'local-evidence-intervention'
def main():
 sh=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert q==calc(d) and q['criteria']==[True,True,True,False,False,True]
 assert all(sh(P/n)==h for n,h in d['code'].items());v=q['total'];assert v['frames']==128 and v['calls']==v['frames']+2*(v['picked']-v['skipped'])==758 and d['checks']==2*(v['true']+v['false'])==608
 for a in d['groups'].values():
    assert a['true']+a['false']+a['outside']+a['skipped']==a['picked']
    for x in ['true','false']:assert 0<=a[x+'_E']<=a[x+'_T']<=a[x] and a[x+'_E']+a[x+'_P']<=a[x]
 assert int(d['conf_true'])==266 and d['conf_kept']==v['true_E']+v['false_E']==298
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_lei.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sh(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'LEI01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED LEI01 / 128 public photos / 758 GPU runs / 304 scored interventions / 608 dual overlap checks / 8 tests / 200 frames')
if __name__=='__main__':main()
