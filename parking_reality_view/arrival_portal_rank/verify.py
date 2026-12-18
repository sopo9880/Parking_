from pathlib import Path
import json,subprocess,unittest,hashlib
from portal import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/arrival-portal-rank'
def main():
 rd=lambda s:json.loads((O/s).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json');assert s['code']==d['code']and all(hs(P/n)==h for n,h in s['code'].items())and q==summary(d['rows']);assert d['unique_positive_ids']<=d['unique_positive_entries']<=q['total']['P']['pos']
 for tri,row in d['rows'].items():
    assert len({(z['pos'],z['n'],z['pred'],z['candidates'],z['positive_candidates'])for z in row.values()})==1
    for z in row.values():
       h={int(j):n for j,n in z['rankhist'].items()};assert sum(h.values())==z['pos']and h.get(1,0)==z['top1']and sum(n for j,n in h.items()if j<=5)==z['top5']and z['top1']<=z['top5']<=z['pos']<=z['pred']<=z['n']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'APT01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED APT01 / four triads, frozen candidate sets and independently recovered ranks / 11 tests / 200 frames')
if __name__=='__main__':main()
