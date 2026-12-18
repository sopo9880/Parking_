from pathlib import Path
import json,subprocess,hashlib,unittest
from transition import summarize,ARMS
P=Path(__file__).resolve().parent;O=P.parent/'reports/turn-transition-memory'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();d=rd('measurements.json');s=rd('seal.json');q=rd('summary.json');assert q==summarize(d['rows'])and s['code']==d['code']and all(hs(P/n)==h for n,h in d['code'].items());assert len(d['rows'])==12 and sum(z['period']=='AM'for z in d['rows'])==6 and s['development']==4 and min(s['windows'].values())>0
 for r in d['rows']:
    for ph in ('0','3'):
       z=r[ph];assert 0<=z['turns']<=z['n'] and 0<=z['unseen_turn_among_known']<=z['seen_cell_in']<=z['n'];assert z['unseen_transition']==z['n']-z['seen_cell_in']+z['unseen_turn_among_known']
       for a in ARMS:assert z[a+'_turntop']<=min(z[a+'_top'],z['turns'])and z[a+'_top']<=z['n'] and 0<=z[a+'_brier_nano']<=2e9*z['n']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_transitions.py')).wasSuccessful()
 zz={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(zz)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in zz.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'TTM01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED TTM01 / 12 evaluation clips and two grid phases / 11 tests / 200 frames')
if __name__=='__main__':main()
