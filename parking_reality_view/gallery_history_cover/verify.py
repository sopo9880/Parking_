from pathlib import Path
import json,subprocess,hashlib,unittest
from cover import summary
P=Path(__file__).resolve().parent;O=P.parent/'reports/gallery-history-cover'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();d=rd('measurements.json');s=rd('seal.json');q=rd('summary.json');assert q==summary(d['rows'])and s['code']==d['code']and all(hs(P/n)==h for n,h in d['code'].items())and len(d['rows'])==6
 assert(s['public'],s['field'],s['trials_per_camera'],s['cameras'])==(216,72,220,12)
 for k,arms in q['totals'].items():
    for a,z in arms.items():assert z['known']==z['correct']+z['wrong']+z['held']==(108 if k=='public'else 72)and z['unknown']==z['reject']+z['bad']==(108 if k=='public'else 36)
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_cover.py')).wasSuccessful()
 zz={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(zz)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in zz.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'GHC01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED GHC01 / 216 public and 72 archived images / 2,640 covers audited / 11 tests / 200 frames')
if __name__=='__main__':main()
