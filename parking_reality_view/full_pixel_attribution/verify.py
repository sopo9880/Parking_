from pathlib import Path
import unittest,json,subprocess,hashlib
from full import aggregate
P=Path(__file__).resolve().parent;O=P.parent/'reports/full-pixel-attribution'
def main():
 rd=lambda f:json.loads((O/f).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');z=rd('summary.json');t=rd('measurements.json');ck=rd('independent_checks.json');assert ck['mismatches']==0 and sum(ck['points_by_stratum'])==ck['points'] and min(ck['points_by_stratum'])>0 and all(hs(P/n)==h for n,h in s['code'].items())
 assert z==aggregate(t)and sum(s['groups'].values())==z['flow']['planned'];allrows=[w for g in t.values()for w in g['strata'].values()if w];assert {key:sum(w.get(key,0)for w in allrows)for key in z['total']}==z['total']
 for w in allrows:
  assert w['scope']==w['unique']+w['unmarked']+w['multi'] and w['unique']==w['oracle']+w['unmatched_truth']+w['outside_matched_box']
  for a in 'MW':assert w[a+'_assigned']==w[a+'_right']+w[a+'_wrong_owner']+w[a+'_unmarked_claim'] and w['unique']==w[a+'_right']+w[a+'_wrong_owner']+w[a+'_unique_unknown']and w[a+'_right']<=w['oracle']
 for k in ['0','1']:assert dict((n[2:],v)for n,v in z['strata'][k].items()if n.startswith('M_'))==dict((n[2:],v)for n,v in z['strata'][k].items()if n.startswith('W_'))
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 items={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(items)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in items.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'FPA01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);print('VERIFIED FPA01 / complete grid conservation and scalar full-set replay / 9 tests / 200 frames')
if __name__=='__main__':main()

