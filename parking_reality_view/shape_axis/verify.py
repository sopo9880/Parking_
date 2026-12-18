from pathlib import Path
import hashlib,json,subprocess,sys
from axis_stats import summary
P=Path(__file__).resolve().parent;OUT=P.parent/'reports/shape-axis'
def main():
 d=json.loads((OUT/'measurements.json').read_bytes());s=json.loads((OUT/'summary.json').read_bytes());assert s==summary(d);nangle=0
 for g,a in d['sites'].items():
    q=a['counts'];assert q['eligible']==q['matched']+q['undetected'] and q['matched']==q.get('round_bay',0)+a['scores']['bay']['S']['n']
    assert q['matched']==q.get('round_body',0)+q.get('multipart_or_absent_body',0)+a['scores']['body']['S']['n']
    for arm,mm in a['scores'].items():
        assert len({z['n'] for z in mm.values()})==1
        for z in mm.values():assert 0<=z['hit15']<=z['n']-z['above45'] and 0<=z['sum_deg']<=90*z['n'];nangle+=z['n']
 assert d['checks']['angles']==nangle==25092 and d['checks']['polygons']==8626
 for f,h in json.loads((OUT/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/f).read_bytes()).hexdigest()==h
 for line in (OUT/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_axis.py')],check=True);v=str(OUT/'AXG01.mp4');stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert (stream['width'],stream['height'],int(stream['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True)
 print('OK: six held-out cameras, 25092 angle checks, scoped coverage, seven synthetic tests and full 200-frame decode.')
if __name__=='__main__':main()
