from pathlib import Path
import json,hashlib,math,unittest,subprocess
from cet_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'crop-error-transfer'
def main():
 sh=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();rd=lambda n:json.loads((O/n).read_bytes())
 d=rd('measurements.json');q=rd('summary.json');s=rd('seal.json');assert q==calc(d) and q['criteria']==[False,False,True,True,True,False] and all(sh(P/n)==h for n,h in s['code'].items())
 for k,r in d.items():
    tr=s['train'][k];assert tr['source']!=k and sum(v['maxgradient']<1e-4 for v in tr['model'].values())==2
    for a,v in r.items():
       pr=v['proof'];assert pr[-1][1]==v['errors'] and sum(x[2]for x in pr)==v['errors'] and all(0<x[2]<=x[1]<=x[0]<=v['n'] for x in pr)
       assert abs(sum(x[2]*x[1]/x[0]for x in pr)/v['errors']-v['ap'])<1e-12 and v['budget']==math.ceil(.1*v['n']) and 0<=v['hits']<=min(v['budget'],v['errors'])
 assert sum(r['F']['n'] for r in d.values())==1936 and sum(r['F']['errors'] for r in d.values())==87
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_cet.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sh(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'CET01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED CET01 / 1936 detections / 87 unmatched / 194 review slots / 8 tests / 200 frames')
if __name__=='__main__':main()
