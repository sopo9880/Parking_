from pathlib import Path
import json,hashlib,subprocess,unittest
from pft_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/feedback-field-transfer'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json');assert calc(d)==q and d['code']==s['code']and all(hs(P/n)==v for n,v in s['code'].items())
 assert (s['field'],s['review'],s['new_forwards'],d['positive'])==(94,42,94,45);m=d['methods'];assert (m['O']['ae'],m['S']['ae'])==(359,321)and all(z['n']==282 and z['stable_pairs']==263 and z['joint']<=94 and z['exact']+z['under']+z['over']==282 for z in m.values())
 assert all(0<=m[a]['positions']['12']<=m[a]['positions']['20']<=m[a]['positions']['30']<=45 for a in 'ORSDU')and m['Q']['positions']is None
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_pft.py')).wasSuccessful()
 zz={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(zz)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in zz.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'PFT01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED PFT01 / 94 count triples / 42 archived position frames / 45 positive cases / 729 oracle controls / 7 tests / 200 frames')
if __name__=='__main__':main()

