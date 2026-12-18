from pathlib import Path
import json,hashlib,subprocess,sys
from uv_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/view-discovery'
def main():
 d=json.loads((O/'measurements.json').read_bytes());s=json.loads((O/'summary.json').read_bytes());assert calc(d['cases'])==s and len(d['cases'])==12;checks=0
 for b in d['cases']:
    for m,v in b['methods'].items():
        n=v['n'];checks+=n*(n-1)//2;assert v['groups']<=v['covered']<=n and v['rare']<=v['correct']<=v['truth'];assert v['false']<=n*(n-1)//2-v['truth']
        assert v['source']=={'two':2,'three':3,'rare':3,'four':4}[b['case']]
        if m=='F':assert v['groups']==3 and v['covered']==n
    assert all(b['methods']['T'][k]<=b['methods']['G'][k] for k in ('covered','false','correct','rare'))
 assert d['checks']==checks
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_cluster.py')],check=True);v=str(O/'UVD01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: twelve bag totals, independent pair/graph checks, six tests and full video decode')
if __name__=='__main__':main()

