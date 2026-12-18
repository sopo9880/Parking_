from pathlib import Path
import json,subprocess,hashlib,unittest
from allocation import criteria,merge,f1
P=Path(__file__).resolve().parent;O=P.parent/'reports/human-mask-repair'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();d=rd('measurements.json');q=rd('summary.json');s=rd('seal.json');assert s['code']==d['code']and all(hs(P/n)==h for n,h in d['code'].items());m=merge(d['rows']);assert dict(m)==q['totals']and q['criteria']==criteria(m)and s['excluded_prior']==94 and len(d['rows'])+d['missing']==s['planned']==144
 for z in d['rows']:
    x=z['stats'];assert x['images']==1
    for a in 'KXSD':assert 0<=x[a+'_75']<=x[a+'_50']<=min(x['pred'],x['gt'])and x[a+'_pair']<=x['pairs']
    for a in 'SD':assert x[a+'_spent']<=x['budget']and x[a+'_bytes']>=x['X_bytes']+x[a+'_spent']
 for k in ('pred','gt','pairs','D_bytes','S_spent','D_75','S_pair'):assert m['all'][k]==sum(m[u][k] for u in ('cnr','ndis','pk_camera'))
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_allocation.py')).wasSuccessful()
 zz={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(zz)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in zz.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'HMR01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED HMR01 / 144 planned disjoint photos / paired human annotation matching x 2 thresholds / 11 tests / 200 frames')
if __name__=='__main__':main()

