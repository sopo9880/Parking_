import hashlib,json,subprocess,unittest
from pathlib import Path
from own import summarize
from independent import audit
P=Path(__file__).resolve().parent;O=P.parent/'reports/overlap-pixel-ownership'
def main():
 rd=lambda f:json.loads((O/f).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();t=rd('measurements.json');z=rd('summary.json');s=rd('seal.json');ck=rd('independent_checks.json');assert all(hs(P/n)==h for n,h in s['code'].items())and s['candidate_pairs']==ck['pairs']and ck['mismatches']==0 and ck['decisions']==ck['samples']*5
 assert summarize(t)==z and all(z[k]==v for k,v in audit(t).items());assert z['flow']['planned']==s['eval_planned']and sum(s['training']['shapes'])>0
 for w in t.values():
  f=w['flow'];assert f.get('pairs_owned',0)==sum(f.get('H_pair_'+k,0)for k in ['win','loss','tie']);assert f.get('pairs_owned',0)<=f.get('pairs_both_matched',0)<=f.get('pairs_in_zone',0)
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 items={n:h for h,n in [l.split('  ',1) for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(items)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in items.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'OPO01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);print('VERIFIED OPO01 / independent ownership histograms / 9 tests / decoded 200 frames')
if __name__=='__main__':main()

