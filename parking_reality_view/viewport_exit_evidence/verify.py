from pathlib import Path
import json,subprocess,hashlib,unittest
from exit import calc,CONDITIONS,ARMS
P=Path(__file__).resolve().parent;O=P.parent/'reports/viewport-exit-evidence'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json');assert q==calc(d)and s['code']==d['code']and all(hs(P/n)==h for n,h in s['code'].items())
 assert (s['development'],s['test'],s['conditions'])==(4,12,4)and len(d['clips'])==12 and [z['period'] for z in d['clips']].count('AM')==6
 for z in d['clips']:
    gold=z['conditions']['base']['N']['gold']
    for k in CONDITIONS:
       v=z['conditions'][k];assert all(w['gold']==gold and 0<=w['tp']<=gold and min(w.values())>=0 for w in v.values())
       for name in ['tp','fp','unknown']:assert v['N'][name]>=v['P'][name]>=v['G'][name]and v['N'][name]>=v['B'][name]
 for k in CONDITIONS:
    for a in ARMS:
       for u in ['tp','fp','unknown','gold']:assert sum(z['conditions'][k][a][u]for z in d['clips'])==q['total'][k][a][u]
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_exit.py')).wasSuccessful()
 zz={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(zz)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in zz.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'VEX01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED VEX01 / 12 evaluation clips x 4 conditions x 4 rules / 10 tests / 200 frames')
if __name__=='__main__':main()
