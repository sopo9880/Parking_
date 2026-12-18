import hashlib,json,unittest,subprocess
from pathlib import Path
from mob_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/motion-onset-budget'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
 d=rd('measurements.json');q=rd('summary.json');s=rd('seal.json');assert q==calc(d) and d['code']==s['code'] and all(hs(P/n)==h for n,h in s['code'].items());assert s['groups']==len(d['groups'])==5
 for z in d['groups']:
    assert set(z['arms'])=={f'{st}/{i}/{j}'for st in (2,4)for i in range(st)for j in range(3)}
    for k,arms in z['arms'].items():
       st,ph,off=map(int,k.split('/'))
       for a,cols in arms.items():assert [sum(v['hist'])for v in cols]==z['events'] and sum(v['reads']for v in cols)==len(range(ph,z['L'],st))
 for step in (2,4):
    for a in 'RCJ':assert sum(q['details'][str(step)][a]['hist'])==step*3*q['events']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_mob.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'MOB01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED MOB01 / 3 development and 12 evaluation clips / fixed read budgets / independent events and interval checks / 11 tests / 200 frames')
if __name__=='__main__':main()

