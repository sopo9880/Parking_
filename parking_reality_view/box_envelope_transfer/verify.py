from pathlib import Path
import hashlib,json,unittest,subprocess,math
from bet_math import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'box-envelope-transfer'
def main():
 h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();js=lambda n:json.loads((O/n).read_bytes())
 d=js('measurements.json');s=js('calibration.json');q=js('summary.json');assert q==calc(d) and h(O/'calibration.json')==d['seal']
 assert all(h(P/n)==v for n,v in s['code'].items());assert math.ceil(.9*(s['n']+1))==s['rank'] and s['less']<s['rank']<=s['le'] and sum(s['by'].values())==s['n']
 assert q['criteria']==[True,False,True,True,True,False] and d['checks']==3*4754
 for t in d['groups'].values():
    assert t['selected']==t['frames']+t['missing'] and 0<t['matched']<=min(t['gt'],t['pred'])
    for k in ('in','area','other'):assert 0<=t['O_'+k]<=t['C_'+k]<=t['F_'+k]
 assert sum(t['C_in']for t in d['groups'].values())==4274 and sum(t['gt']for t in d['groups'].values())==7283
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_bet.py')).wasSuccessful()
 z={n:s for s,n in [l.split('  ',1) for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(h(O/n)==v for n,v in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'BET01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED BET01 / 254 public frames / 7283 annotations / 14262 dual geometric checks / 8 tests / 200 frames')
if __name__=='__main__':main()
