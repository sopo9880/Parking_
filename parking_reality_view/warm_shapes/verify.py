from pathlib import Path
import json,hashlib,subprocess,sys,math
from stat_wps import calculate
P=Path(__file__).resolve().parent;O=P.parent/'reports/warm-shapes'
def median(v):
 v=sorted(v);n=len(v);return (v[(n-1)//2]+v[n//2])/2
def main():
 d=json.loads((O/'measurements.json').read_bytes());r=json.loads((O/'summary.json').read_bytes());assert calculate(d)==r and len(d['matched'])==6 and all(len(z)==6 for z in d['matched']);assert [x['arm'] for x in d['blocks']]==list('OSDSDODOS')
 for k in 'OSD':
    s=[x for x in d['blocks'] if x['arm']==k];q=r['by'][k];assert len(s)==3
    for x in s:
        assert len(x['pre_ms'])=='OSD'.index(k) and len(x['real_ms'])==6 and all(math.isfinite(y) and y>0 for y in x['real_ms']+x['pre_ms']);parts=sum(x[y] for y in ('entry_ms','import_ms','setup_ms'))+sum(x['pre_ms'])+x['real_ms'][0];assert 0<=x['total_first_ms']-parts<1000
    assert q['first']==median(x['real_ms'][0] for x in s) and q['steady']==median(y for x in s for y in x['real_ms'][2:]) and q['total']==median(x['total_first_ms'] for x in s)
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_wps.py')],check=True);v=str(O/'WPS01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: nine startup processes, timing decomposition, output equality, six tests and full video decode')
if __name__=='__main__':main()

