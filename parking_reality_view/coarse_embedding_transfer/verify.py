from pathlib import Path
import json,hashlib,unittest,subprocess
from vectors import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/coarse-embedding-transfer'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();s=rd('seal.json');d=rd('measurements.json');q=rd('summary.json')
 assert all(hs(P/n)==v for n,v in s['code'].items())and s['count']==832 and len(d['rows'])==12 and d['ids']==213 and sum(d['population'].values())==d['crops']==571 and aggregate(d['rows'])==q
 for k,z in d['rows'].items():
  a,b=k.split('>');n=d['population'][a];g=d['population'][b]
  for r in z.values():
   h={int(i):v for i,v in r['hist'].items()};assert r['n']==n and r['pairs']==n*g and sum(h.values())==r['positive']and max(h,default=0)<=g;assert all(sum(v for i,v in h.items()if i<=c)==r['top'+str(c)]for c in (1,5,10))
 assert [q['total']['A'][k]for k in ('n','positive','pairs','top1','top5')]==[1713,1116,243056,47,149]
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'CEV01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED CEV01 / 243056 pairwise options per method / 9 tests / 200 frames')
if __name__=='__main__':main()
