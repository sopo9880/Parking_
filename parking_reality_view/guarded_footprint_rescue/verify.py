from pathlib import Path
import json,hashlib,unittest,subprocess
from rescue import summary
P=Path(__file__).resolve().parent;O=P.parent/'reports/guarded-footprint-rescue'
def main():
 rd=lambda f:json.loads((O/f).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();rows=rd('measurements.json');s=rd('seal.json');z=rd('summary.json');assert all(hs(P/n)==h for n,h in s['code'].items()) and s['photos']==len(rows)==48 and s['passes']==len(rows)*3 and summary(rows)==z
 assert {g:sorted(r['unit']for r in rows if r['site']==g)for g in ['ufpr04','pucpr']}=={g:list(range(24)) for g in ['ufpr04','pucpr']}
 audit=rd('budget_audit.json');assert len(audit)==len(rows) and all(u['full_D']==u['full_X'] and u['quota']==min(u['in_D'],u['in_X']) and max(u['D_hits'],u['X_hits'])<=u['quota'] for u in audit)
 for r,u in zip(rows,audit,strict=True):
  ar=r['arms'];y=ar['Y']
  for k,v in ar.items():
   assert v['count_error']==abs(v['pred']-v['truth'])and 0<=v['m75']<=min(v['m50'],v['truth'],v['pred']) and v['b50']<=min(v['pred'],v['truth'])
   assert 0<=v['newsmall50']<=min(v['new50'],v['small50'])and v['new_intersection']<=v['new_area']<=v['base_missing_area']and v['extra_old_compatible']<=v['extra_uncredited']
   if k in 'ADX':assert v['pred']==y['pred']+v['add']and v['m50']==y['m50']+v['new50']and v['small50']==y['small50']+v['newsmall50']and v['add']==v['extra_uncredited']+v['new50']
  assert r['unit']==u['unit'] and r['site']==u['site'] and ar['D']['add']==u['in_D'] and ar['X']['add']==u['in_X'] and max(u['in_D'],u['in_X'])<=ar['A']['add']
 for arm,k in [(a,k)for a in 'YHADX'for k in z['totals']['all'][a]]:
  assert sum(r['arms'][arm].get(k,0)for r in rows)==z['totals']['all'][arm][k]
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 items={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(items)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in items.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'GFR01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);print('VERIFIED GFR01 / 48 fresh public image observations and 144 native inference passes / 9 tests / 200 frames')
if __name__=='__main__':main()
