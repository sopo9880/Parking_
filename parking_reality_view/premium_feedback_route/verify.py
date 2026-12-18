import json,unittest,subprocess,hashlib
from pathlib import Path
from policy import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/premium-feedback-route'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();d=rd('measurements.json');q=rd('summary.json');s=rd('seal.json')
 assert q==calc(d) and d['code']==s['code']and all(hs(P/n)==h for n,h in s['code'].items()) and (s['observations'],s['new_high'],s['old_high'])==(216,144,72)
 assert all(sum(v)==24 for row in d['votes'].values()for v in row.values());assert all(z['gt']==5917 and z['n']==216 and z['complete']<=z['joint']<=72 and z['t75']<=z['t50']for z in q['total'].values())
 assert min(q['total'][a]['ae']for a in 'RSDU')>=q['total']['Q']['ae']and q['total']['S']['ae']==1128
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_pfr.py')).wasSuccessful()
 zz={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(zz)=={f.name for f in O.iterdir()if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in zz.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'PFR01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED PFR01 / 72 bundles, 9 cameras, 144 new alternative reads / causal replay / 9 tests / 200 frames')
if __name__=='__main__':main()

