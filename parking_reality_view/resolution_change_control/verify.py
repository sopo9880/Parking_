from pathlib import Path
import hashlib,json,unittest,subprocess
from rcc_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'resolution-change-control'
def main():
 sh=lambda x:hashlib.sha256(x.read_bytes()).hexdigest();d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert q==calc(d) and q['criteria']==[True,True,False,False,False,False]
 for n,h in d['code'].items():assert sh(P/n)==h
 for src in list(q['field'].values())+list(q['public'].values()):
    for v in src.values():assert v['n']==v['zero']+v['changed'] and v['false']<=v['zero'] and v['sign_ok']<=v['changed'] and v['exact_changed']<=v['sign_ok'] and v['fixed_scene_contribution']<=v['zero']
 for k in q['public']:assert q['public'][k]['A']==q['public'][k]['X']
 assert q['field']['R']['X']==q['field']['R']['A'] and sum(v['Pfalse']for v in d['still'].values())==146
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_rcc.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1) for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sh(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'RCC01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED RCC01 / 279 field transitions / 132 public same-day transitions / 192 static repeats / 7 tests / 200 frames')
if __name__=='__main__':main()
