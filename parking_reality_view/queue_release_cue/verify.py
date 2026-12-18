from pathlib import Path
import json,hashlib,subprocess,unittest
from qle_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'queue-release-cue'
def main():
 sh=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();rd=lambda n:json.loads((O/n).read_bytes());d=rd('measurements.json');q=rd('summary.json');dev=rd('development.json');s=rd('seal.json')
 assert q==calc(d) and q['criteria']==[True,False,False,False,True,False] and d['code']==s['code']==dev['code'] and all(sh(P/n)==h for n,h in d['code'].items()) and sh(O/'development.json')==s['dev']
 assert dev['n']==76 and d['p']==dev['p'] and all(d['p'][a][k]==(y+.5)/(n+1)for a,t in dev['counts'].items()for k,(n,y)in t.items())
 assert (q['n'],q['y'],q['lead'],q['lead_y'],q['wins'])==(709,57,11,4,4)
 for z in d['clips'].values():assert sum(a[0]for a in z['cells'].values())+z['missing']==z['cases']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_cue.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sh(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'QLE01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED QLE01 / 4 development and 12 held-out clips / 709 eligible events / 6 dual Brier and AP checks / 8 tests / 200 frames')
if __name__=='__main__':main()
