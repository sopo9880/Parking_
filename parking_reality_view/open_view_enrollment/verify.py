from pathlib import Path
import json,subprocess,hashlib,unittest
from enroll import summarize
P=Path(__file__).resolve().parent;O=P.parent/'reports/open-view-enrollment'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();d=rd('measurements.json');s=rd('seal.json');q=rd('summary.json');assert q==summarize(d['rows']) and s['code']==d['code']and all(hs(P/n)==h for n,h in s['code'].items())and len(d['rows'])==5
 assert (s['calibration_images'],s['unique_evaluation_images'],s['feature_forwards'])==(36,108,288)and set(s['calibration'])==set('TJQ')
 for k,arms in q['totals'].items():
    for a,v in arms.items():assert v['known']==v['right']+v['wrong']+v['held']==54 and v['unknown']==v['rejected']+v['false_accept']==(54 if k=='public'else 27)
    assert arms['V']['false_accept']<=arms['Q']['false_accept'] and arms['V']['held']>=arms['Q']['held']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_enroll.py')).wasSuccessful()
 zz={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(zz)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in zz.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'OVE01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED OVE01 / 288 local forwards / 5 galleries, 189 query decisions per method / 11 tests / 200 frames')
if __name__=='__main__':main()

