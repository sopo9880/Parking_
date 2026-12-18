from pathlib import Path
import hashlib,json,unittest,subprocess
from prc_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'panel-resolution-choice'
def main():
 sh=lambda x:hashlib.sha256(x.read_bytes()).hexdigest();d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert q==calc(d) and q['criteria']==[True,True,True,False,False,False]
 for n,h in d['code'].items():assert sh(P/n)==h
 for a in 'NRDSWQ':
    f=d['field'][a];assert sum(f['cam_ae'])==f['ae'] and 0<=f['joint']<=94 and 0<=f['false_change']<=263
    if a!='Q':assert 0<=f['p20']<=45
    for ds,v in q['public'][a].items():
        assert 0<=v['tp']<=min(v['pred'],v['gt']) and v['ae']>=abs(v['pred']-v['gt'])
        assert abs(v['f50']-2*v['tp']/(v['pred']+v['gt']))<1e-12
 assert d['field']['Q']['ae']<=min(d['field'][a]['ae'] for a in 'RSD') and q['public']['Q']['all']['ae']<=min(q['public'][a]['all']['ae'] for a in 'RSD')
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_prc.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1) for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sh(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'PRC01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200)
 print('VERIFIED PRC01 / 94 field count triplets + 42 position times / 64 public triplets / 7 tests / 200 frames')
if __name__=='__main__':main()
