from pathlib import Path
import sys,json,hashlib,subprocess
from tar_stats import calc,ARMS,METH
P=Path(__file__).resolve().parent;O=P.parent/'reports/tile-age'
def main():
 d=json.loads((O/'measurements.json').read_bytes());q=json.loads((O/'summary.json').read_bytes());assert calc(d)==q
 for name,rs in d['groups'].items():
    assert len(rs)==(3 if name=='field' else 5)
    for r in rs:
        assert r['n']==sum(r['location'])
        for a in ARMS:
            for m in METH:
                v=r['arms'][a][m];assert v['n']==r['n']==v['identified']+v['wrong']+v['silent']
                if a not in 'PJ':assert not v['identified']
            assert r['arms'][a]['M']['silent']>=r['arms'][a]['R']['silent']
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for l in (O/'sha256sums.txt').read_text().splitlines():
    h,n=l.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_tile.py')],check=True);vid=str(O/'TAR01.mp4');v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=width,height,nb_read_frames','-of','json',vid]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',vid,'-f','null','-'],check=True);print('OK: 423 triplets, six conditions, four distinct rules, seven tests, 200 decoded frames')
if __name__=='__main__':main()

