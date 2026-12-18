from pathlib import Path
import json,hashlib,unittest,subprocess
from joins import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/crop-track-crosswalk'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json')
 assert all(hs(P/n)==v for n,v in s['code'].items())and s['n']==1171 and s['nc']==832 and d['source_labels']==310 and len(d['rows'])==4 and aggregate(d['rows'],d['consistency'])==q
 for z in d['rows'].values():
  for a,v in z.items():assert v['unique_frame_shape']<=v['shape']<=v['time']<=v['ans']<=v['n'] and v['time']+v['contradicted']==v['ans'] and v['shifted']<=v['ans']
  assert z['N']['ans']==z['N']['n']
 for a,r in q['total'].items():assert r['n']==1171 and d['consistency'][a]['source_answered']<=310
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'CTX01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED CTX01 / 1171 withheld-camera probes / 9 tests / 200 frames')
if __name__=='__main__':main()
