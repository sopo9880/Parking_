from cbi_stats import calc
from pathlib import Path
import json,sys,subprocess,hashlib
OUT=Path(__file__).resolve().parents[1]/'reports/count-bands'
def main():
    d=json.loads((OUT/'measurements.json').read_bytes());assert calc(d)==json.loads((OUT/'summary.json').read_bytes()) and len(d['calibration'])==5
    def check(z):assert z['hit']+z['above']+z['below']==z['n'] and z['width']>=0 and z['max_width']*z['n']>=z['width']
    for m in d['site'].values():
        p=m['panels'];check(p);assert p['n']==282 and 0<=m['joint']<=94 and 0<=m['tight']<=94 and m['blocks']==10
        for z in m['per_panel']:check(z);assert z['n']==94
        assert p['hit']==sum(z['hit'] for z in m['per_panel'])
    for g in d['public'].values():
        for z in g.values():check(z)
    assert d['discrepancies']==0 and d['ranks']==8
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_cbi.py'))],check=True)
    v=OUT/'CBI01.mp4';r=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',str(v)]))['streams'][0];assert (r['width'],r['height'],int(r['nb_read_frames']))==(960,540,200)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(v),'-f','null','-'],check=True)
    for row in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=row.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: 94 three-panel observations, public test accounting, six tests and synthetic 200-frame demo')
if __name__=='__main__':main()

