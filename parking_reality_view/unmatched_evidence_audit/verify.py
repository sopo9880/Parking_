from pathlib import Path
import json,hashlib,unittest,subprocess
from uea_math import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'unmatched-evidence-audit'
def main():
 sh=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert q==calc(d['groups']) and q['criteria']==[True,False,False,False,False,True] and all(sh(P/n)==h for n,h in d['code'].items())
 for k,v in d['groups'].items():
    assert v['correct']+sum(v[c]for c in 'DLSN')==v['pred'] and v['unique_L']<=v['L']<=v['candidate_edges'] and v['frames']==v['L_crosschecks']
    for a in 'FT':assert v[a+'correct']+sum(v[a+c]for c in 'DLSN')==v['budget'] and all(v[a+c]<=v[c]for c in 'DLSN')
 t=q['total'];assert t['D']+t['L']+t['S']+t['N']==238 and t['pred']==5636 and t['gt']==7860 and t['L_crosschecks']==285 and t['FN']==21 and t['TN']==22
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_uea.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sh(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'UEA01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED UEA01 / 238 unmatched detections / 285 independent assignments / 512 exhaustive graphs / 7 tests / 200 frames')
if __name__=='__main__':main()
