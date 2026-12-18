from qrc_stats import calc
from pathlib import Path
import hashlib,json,subprocess,sys
P=Path(__file__).resolve().parent;OUT=P.parent/'reports/local-residual-bands'
def main():
    d=json.loads((OUT/'measurements.json').read_bytes());s=json.loads((OUT/'summary.json').read_bytes());assert s==calc(d) and s['passed']==sum(s['criteria'])
    def check(v,n):assert v['hit']+v['below']+v['above']==v['n']==n and v['n']*v['max_width']>=v['width']>=0 and 0<=v['fallback']<=n and v['outside_distance']>=v['below']+v['above']
    ns={'cnr':788,'pklot':128,'epfl':649,'ndis':259}
    for mode,groups in d['public'].items():
        assert set(groups)==set(ns)
        for g,vs in groups.items():
            for v in vs.values():check(v,ns[g])
    for m in d['site'].values():
        check(m['panels'],282);assert max(0,m['panels']['hit']-188)<=m['joint']<=min(94,m['panels']['hit']//3) and 0<=m['tight']<=94
    assert d['validated']==5*(2*sum(ns.values())+282) and d['cb_reproduced']==sum(ns.values())+282 and d['discrepancies']==0 and sum(d['calibration'].values())==875
    for n,h in json.loads((OUT/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
    subprocess.run([sys.executable,'-B',str(P/'test_qrc.py')],check=True)
    v=OUT/'QRC01.mp4';r=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',str(v)]))['streams'][0];assert (r['width'],r['height'],int(r['nb_read_frames']))==(960,540,200)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(v),'-f','null','-'],check=True)
    for row in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=row.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: 19650 endpoint checks, 2106 CBI comparisons, aggregate accounting, six synthetic tests; decoded 200 frames.')
if __name__=='__main__':main()
