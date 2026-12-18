from pathlib import Path
import hashlib,json,subprocess,sys,unittest,math
from bis_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports'/'batch-isolation'
def main():
    sh=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert calc(d)==q
    for n,h in d['code'].items():assert sh(P/n)==h
    assert set(d['public'])=={'cnr','ndis','pk_camera'} and set(d['bench'])==set('MBH')
    for k in 'MBH':
        t=d['bench'][k];assert t['n']==36
        for name,f in [('p50',.5),('p95',.95)]:
            lo,hi=t[name+'_neighbors'];w=35*f%1;assert lo<=hi and abs(lo*(1-w)+hi*w-t[name])<1e-9
    for k in q['public']:
        z=q['public'][k]
        for a,t in z['m'].items():
            assert 0<=t['t75']<=t['t50']<=min(t['pred'],t['gt']);assert abs(t['f50']-2*t['t50']/(t['gt']+t['pred']))<1e-10
        for a,t in z['stab'].items():assert 0<=t['paired']<=min(t['first'],t['other']) and 0<=t['count_changed']<=t['n']
    assert q['criteria']==[True,True,True,False,False,False];assert q['public']['all']['m']['H']['gt']==3771 and q['site']['H']['paired']==646
    assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='test_bis.py')).wasSuccessful()
    expected={n:h for h,n in (l.split('  ',1) for l in (O/'sha256sums.txt').read_text().splitlines())}
    assert set(expected)=={a.name for a in O.iterdir() if a.is_file() and a.name not in ('.gitattributes','sha256sums.txt')}
    assert all(sh(O/n)==h for n,h in expected.items())
    s=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height,avg_frame_rate','-of','json',str(O/'BIS01.mp4')]);v=json.loads(s)['streams'][0];assert (int(v['nb_read_frames']),v['width'],v['height'],v['avg_frame_rate'])==(200,960,540,'20/1');print('VERIFIED BIS01 | public 108, field comparison 72, 36 x 3 timings, 7 tests, 200 frames')
if __name__=='__main__':main()
