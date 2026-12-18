from pathlib import Path
import subprocess,json,hashlib,unittest
from mdg import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'mask-duplicate-guard'
def main():
 sh=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();load=lambda n:json.loads((O/n).read_bytes());d=load('measurements.json');q=load('summary.json');s=load('seal.json')
 assert q==calc(d['groups']) and q['criteria']==[True,True,False,False,True,False] and s['records']==sum(d['selected'].values())==226 and all(sh(P/n)==h for n,h in s['code'].items())
 assert d['checks']==1792 and d['mask_checks']==184 and d['mask_copies']==4435
 for k,tab in d['groups'].items():
    o=tab['O'];assert all(t['frames']==o['frames'] and t['gt']==o['gt'] and t['pred']<=o['pred'] and t['pairs50']<=o['pairs50'] and t['pairs75']<=o['pairs75'] and 0<=t['competing']<=t['pred']-t['pairs50'] for t in tab.values())
    assert tab['M']['removed_in_frame']==tab['Q']['removed_in_frame']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_mdg.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sh(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'MDG01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED MDG01 / 226 GPU frames / 4435 native masks / 1792 dual match counts / 7 tests / 200 frames')
if __name__=='__main__':main()
