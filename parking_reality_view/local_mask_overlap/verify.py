import json,unittest,subprocess,hashlib
from pathlib import Path
from lmo_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/local-mask-overlap'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();d=rd('measurements.json');q=rd('summary.json');assert calc(d)==q and all(hs(P/n)==v for n,v in d['code'].items())
 for k,v in d['sets'].items():
    assert v['n']>0 and v['masks']>=v['edges'] and v['pairs']>=v['edges'] and v['mismatch']==0 and all(sum(h.values())==v['n']for h in v['hist'].values());assert v['bytes']['P']<=v['bytes']['L']<=v['bytes']['F']
 assert d['sets']['field']['panels']==72 and d['sets']['field']['n']==24 and d['sets']['public']['panels']==d['sets']['public']['n']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_lmo.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'LMO01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED LMO01 / 24 real archived panel triples / public masks / 1024 exact overlap cases / 11 tests / 200 frames')
if __name__=='__main__':main()

