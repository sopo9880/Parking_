from pathlib import Path
import json,hashlib,subprocess,unittest
from bounds import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/window-distinct-bounds'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json');rr=d['rows'];assert len(rr)==s['windows']==52 and s['code']==d['code']and all(hs(P/n)==v for n,v in s['code'].items())and q==summarize(rr);assert len({(r['tri'],r['seconds'],r['start_sec'])for r in rr})==52
 for r in rr:
    assert r['all_raw_unique']>=r['unique']==r['n']-r['true_links']and r['lower']['B']<=r['lower']['T']<=min(r['lower']['P'],r['lower']['F'])
    for a in 'TFP':
       assert 0<=r['excluded'][a]<=r['true_links'];assert r['excluded'][a]!=0 or r['lower'][a]<=r['unique']
 for sec in (30,60):
    z=[r for r in rr if r['seconds']==sec];assert len(z)==(36 if sec==30 else 16)
    for a in 'BTFP':
       k=q['slices'][str(sec)][a];assert sum(r['lower'][a]>r['unique']for r in z)==len(z)-k['covered'];assert abs(np.mean([r['n']-r['lower'][a]for r in z])-k['mean_width'])<1e-12
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'WDB01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED WDB01 / 52 windows and exact brute-force comparisons / 11 tests / 200 frames')
if __name__=='__main__':main()
