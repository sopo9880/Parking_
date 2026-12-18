from pathlib import Path
import json,hashlib,subprocess,unittest
from axis import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/axial-heading-memory'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');r=rd('measurements.json');q=rd('summary.json')
 assert len(r)==len(s['outputs'])==s['clips']==12 and all(len(f)==2 and all(len(v)==64 for v in f.values())for f in s['outputs'].values())and all(hs(P/n)==v for n,v in s['code'].items())and summary(r)==q
 for z in r:
  for m in ('base','stress'):
   for a in 'TIM':
    rows=z[m];t=rows['all'][a];assert all(t[k]==sum(rows[j][a][k]for j in ('still','forward','reverse','other'))for k in t)
    assert all(0<=v[a]['hit']<=v[a]['ans']<=v[a]['total']and v[a]['wrong_half']+v[a]['hit']<=v[a]['ans']for v in rows.values())
    assert t['total']==z['base']['all']['T']['total']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'AHM01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED AHM01 / 12 clips, 2 perturbations and 3 causal rules / 9 tests / 200 frames')
if __name__=='__main__':main()
