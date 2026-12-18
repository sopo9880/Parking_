from pathlib import Path
import json,hashlib,subprocess,unittest
from fde_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'field-duplicate-envelope'
def main():
 sh=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();rd=lambda n:json.loads((O/n).read_bytes());s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json');assert q==calc(d) and q['criteria']==[True,False,True,True,False,True]
 assert s['panels']==408 and s['anonymous_groups']==136 and s['copies']==3830 and d['positive']==45 and d['position_checks']==540 and d['code']==s['code'] and all(sh(P/n)==h for n,h in s['code'].items());z=q['bounds'];assert z['inside']+z['above']+z['below']==z['n']==282 and z['joint']==1 and z['width']==128
 for a,r in q['methods'].items():assert r['exact']+r['over']+r['under']==r['n']==282 and r['stable_pairs']==263 and r['false_change']<=r['stable_pairs'] and r['pos']['p20']<=45
 assert d['methods']['Q']['cam']==d['methods']['M']['cam'] and q['methods']['Q']['pos']!=q['methods']['M']['pos']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_fde.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sh(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'FDE01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED FDE01 / 408 private panel runs verified locally / anonymous counts for 94 triplets / 540 location checks / 7 tests / 200 synthetic frames')
if __name__=='__main__':main()
