from pathlib import Path
import json,subprocess,hashlib,unittest
from veto import totals,MODES,ARMS
P=Path(__file__).resolve().parent;O=P.parent/'reports/return-witness-veto'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json');assert q==totals(d)and s['code']==d['code']and all(hs(P/n)==h for n,h in s['code'].items())
 assert len(d['clips'])==12 and [x['period']for x in d['clips']].count('PM')==6
 old=json.loads((O.parent/'viewport-exit-evidence'/'measurements.json').read_bytes())
 for z,prior in zip(d['clips'],old['clips'],strict=True):
    assert all(prior['conditions']['both']['G'][u]==z['m']['short']['G'][u]for u in ('tp','fp','unknown','gold'))
    for k in MODES:
       g=z['m'][k]['G'];n=g['tp']+g['fp']+g['unknown']
       for a in ARMS:
          v=z['m'][k][a];assert sum(v[u]for u in ('tp','fp','unknown','removed_self','removed_other'))==n and all(v[u]<=g[u] for u in ('tp','fp','unknown'))and v['gold']==g['gold']and min(v.values())>=0
 for k in MODES:
    for a in ARMS:
       for u in ('tp','fp','unknown','gold','removed_self','removed_other','late'):assert q['total'][k][a][u]==sum(z['m'][k][a][u]for z in d['clips'])
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_veto.py')).wasSuccessful()
 zz={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(zz)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in zz.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'RWV01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED RWV01 / 12 held-out clips x 3 gap regimes x 4 rules / exact VEX01 baseline / 11 tests / 200 frames')
if __name__=='__main__':main()

