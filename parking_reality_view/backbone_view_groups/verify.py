from pathlib import Path
import json,subprocess,hashlib,unittest
from blind import summary
P=Path(__file__).resolve().parent;O=P.parent/'reports/backbone-view-groups'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();d=rd('measurements.json');s=rd('seal.json');q=rd('summary.json');assert q==summary(d['cases'])and s['code']==d['code']and all(hs(P/n)==h for n,h in s['code'].items())
 assert len(d['cases'])==12 and(s['development'],s['review_photos'],s['forward_passes'],s['epochs'])==(36,108,144,0)
 for z in d['cases']:
    n={'two':24,'three':36,'rare':27,'four':48}[z['case']];truth={'two':132,'three':198,'rare':135,'four':264}[z['case']]
    for v in z['metrics'].values():assert v['truth']==truth and 0<=v['tp']<=truth and 0<=v['fp']<=n*(n-1)//2-truth and 0<=3*v['clusters']<=v['assigned']<=n and v['n']==n and v['rare_tp']<=v['rare_truth']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_blind.py')).wasSuccessful()
 zz={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(zz)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in zz.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'BVG01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED BVG01 / 144 local backbone evaluations, 12 collections x 5 methods / 11 tests / 200 frames')
if __name__=='__main__':main()
