import json,unittest,hashlib,subprocess
from pathlib import Path
from timing import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/handoff-time-density'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
 d=rd('measurements.json');q=rd('summary.json');s=rd('seal.json');a=rd('diagnostic.json');assert q==sumup(d['rows'])and d['code']==s['code']and all(hs(P/n)==h for n,h in d['code'].items());assert set(d['rows'])=={'123','124','134','234'};u=Counter()
 for g,rr in d['rows'].items():
    nn={(v['n'],v['pos'])for v in rr.values()};assert len(nn)==1;n,pos=nn.pop();z=a['per'][g];assert sum(z['interval'].values())==n and z['interval'].get('short',0)==pos;u.update(z['interval'])
    for k,t in rr.items():
       assert t['pos']==t['tp']+t['miss']and t['pred']==t['tp']+t['wrong']and t['absent_fp']<=t['wrong']<=t['pred']<=t['n']
       assert all(z['clean'][k][h]<=t[h]for h in ('n','pos','tp','pred'))
 assert u==Counter(a['pooled'])and a['unique_short_vehicle_ids']<=a['unique_short_target_events']<=u['short']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'HTD01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED HTD01 / four triplets and independent opportunity decomposition / 11 tests / 200 frames')
if __name__=='__main__':main()
