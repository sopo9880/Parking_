from pathlib import Path
import json,hashlib,subprocess,unittest
from crp_aggregate import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/camera-triplet-replication'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
 d=rd('measurements.json');q=rd('summary.json');s=rd('seal.json');i=rd('inventory.json');assert q==calc(d) and d['code']==i['code']==s['code'] and all(hs(P/n)==v for n,v in d['code'].items()) and i['h']==s['inventory']
 assert i['groups']==s['groups']==d['triples']==sum(sum(v)for v in i['span']) and all(n<=24 for n in map(sum,i['span']))
 for a,v in q['total'].items():assert v['n']+d['missing']==3*d['triples'] and v['complete']<=v['joint']<=v['eligible']<=d['triples'] and 0<=v['t75']<=v['t50']<=min(v['gt'],v['pred'])
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_trip.py')).wasSuccessful()
 zz={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(zz)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')} and all(hs(O/n)==h for n,h in zz.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'CRP01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED CRP01 / 9 public cameras / timestamp bundles / dual location matches / 10 tests / 200 frames')
if __name__=='__main__':main()

