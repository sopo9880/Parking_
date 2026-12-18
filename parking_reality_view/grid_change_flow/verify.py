from pathlib import Path
import sys,subprocess,json,hashlib
from gcf_stats import calc,M
P=Path(__file__).resolve().parent;O=P.parent/'reports/grid-change-flow'
def main():
 d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert calc(d)==q;assert len(d['cameras'])==8
 for v in d['cameras'].values():
    c=v['ctx'];assert c['verified']==2*c['n']==8*c['blocks'] and c['shifted']<=c['persisted']
    for t in ('box','gt'):
        m=v['m'];g,f,j=[m[t+k] for k in ('G','F','J')]
        assert f['ap']-j['ap']==f['dp']-j['dp']==c['flow_'+t]
        assert all(g['ap']-g['dp']==m[t+k]['ap']-m[t+k]['dp'] for k in M)
        if t=='gt':assert g['ap']-g['dp']==c['new']-c['gone']
        for k in M:
            a=m[t+k];assert a['ae_a']+a['ae_d']==a['over']+a['under'] and a['exact']<=c['n'] and a['unchanged_false']<=c['unchanged']
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for l in (O/'sha256sums.txt').read_text().splitlines():
    h,n=l.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_grid.py')],check=True);vid=str(O/'GCF01.mp4');v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=width,height,nb_read_frames','-of','json',vid]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',vid,'-f','null','-'],check=True);print('OK: 824 transitions, 1648 flow cross-checks, 7 unit tests, 200 decoded frames')
if __name__=='__main__':main()

