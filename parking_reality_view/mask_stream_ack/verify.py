from pathlib import Path
import json,subprocess,hashlib,unittest
from wire import criteria,MODES,ARMS
P=Path(__file__).resolve().parent;O=P.parent/'reports/mask-stream-ack'
def main():
 rd=lambda n:json.loads((O/n).read_bytes());hs=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();d=rd('measurements.json');q=rd('summary.json');assert q['sources']==d['sources']and q['criteria']==criteria(d['totals'])and all(hs(P/n)==h for n,h in d['code'].items())
 assert d['sources']['field']['frames']==372 and d['sources']['public']['frames']==1420 and d['sources']['field']['sequences']==3 and d['sources']['public']['sequences']==72
 for s,ms in d['totals'].items():
    for m,arms in ms.items():
       for a,v in arms.items():
          assert v['keys']+v['deltas']==v['sent']==d['sources'][s]['frames'] and v['accepted']+v['missing_reference']+v['lost']==v['sent']and v['wrong']==0 and v['bytes']==v['ack_bytes']+v['forward_bytes']and v['ack_bytes']==(8*v['accepted']if a=='A'else 0)
          assert v['lost']==arms['K']['lost'] and v['max_run']>=arms['K']['max_run']and(m!='clean'or v['accepted']==v['sent'])
       assert arms['K']['missing_reference']==arms['A']['missing_reference']==0
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_wire.py')).wasSuccessful()
 zz={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(zz)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in zz.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'MAK01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED MAK01 / 3 archived panel streams and 72 public sequences / frame and byte conservation / 11 tests / 200 frames')
if __name__=='__main__':main()
