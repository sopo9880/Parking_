from pathlib import Path
import hashlib,json,unittest,subprocess,math
from mrc_stats import A,calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'mirror-compute'
def main():
 sh=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert q==calc(d) and q['criteria']==[True,True,False,False,False,False] and d['checks']==2112 and d['shapes']=={'[(544, 960), (768, 1344)]':192}
 for n,h in d['code'].items():assert sh(P/n)==h
 for z in q['groups'].values():
    m=z['m'];x=z['diag'];assert z['extra_tp']==x['recovered']-x['lost'] and m['O']['t50']+x['f_only']-x['o_only']==m['F']['t50']
    for a in A:
        t=m[a];assert 0<=t['t75']<=t['t50']<=min(t['gt'],t['pred']) and abs(t['f50']-2*t['precision']*t['recall']/(t['precision']+t['recall']))<1e-10
 for v in d['times'].values():
    for k,t in [('p50',.5),('p95',.95)]:
        a,b=v[k+'_neighbors'];w=23*t%1;assert abs(v[k]-((1-w)*a+w*b))<1e-8
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_mrc.py')).wasSuccessful()
 z={n:h for h,n in [l.split('  ',1) for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(z)=={f.name for f in O.iterdir() if f.is_file() and f.name not in ('.gitattributes','sha256sums.txt')} and all(sh(O/n)==h for n,h in z.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'MRC01.mp4')]))['streams'][0];assert (v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);print('VERIFIED MRC01 / 192 public / 2,112 assignments / 7 tests / 200 frames')
if __name__=='__main__':main()
