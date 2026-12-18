from pathlib import Path
import json,hashlib,unittest,subprocess
from sst_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'screen-scale-transfer'
def main():
 sh=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert q==calc(d) and q['criteria']==[True,False,False,False,True,False] and d['checks']==675
 for n,h in d['code'].items():assert sh(P/n)==h
 assert set(d)=={'methods','tested','reviews','positives','checks','cached','engine','code'}
 for a,v in d['methods'].items():
    assert set(v)=={'cam','pos','joint'} and len(v['cam'])==3
    assert 0<=v['joint']<=min(x['exact'] for x in v['cam']) and 0<=v['pos']['p12']<=45 and 0<=v['pos']['p20']<=45 and 0<=v['pos']['p30']<=45
    for x in v['cam']:
        assert set(x)=={'n','ae','exact','over','under','stable_pairs','false_change','false_size'} and x['n']==94 and x['n']==x['exact']+x['over']+x['under']
        assert x['ae']>=x['over']+x['under'] and 0<=x['false_change']<=x['stable_pairs']<=93 and x['false_size']>=x['false_change']
    assert abs(sum(x['ae'] for x in v['cam'])/282-q['summary'][a]['mae'])<1e-12
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_sst.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1) for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sh(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'SST01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);print('VERIFIED SST01 / 94 three-view count samples / 45 occupied location checks / 675 comparisons / 7 tests / 200 frames')
if __name__=='__main__':main()
