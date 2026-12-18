from stats import OUT,calc
from pathlib import Path
import json,sys,subprocess,hashlib
def main():
    d=json.loads((OUT/'measurements.json').read_bytes());assert calc(d)==json.loads((OUT/'summary.json').read_bytes()) and d['differences']==0
    assert sum(z['selected'] for z in d['groups'].values())==144 and d['graph_checks']==sum(z['scored'] for z in d['groups'].values())
    for z in d['groups'].values():
        for k,m in z['matrix'].items():
            assert sum(map(sum,m))==z['truth']+z['pred']-z['matched'] and sum(m[0])+sum(m[1])==z['truth'] and sum(m[2])==z['pred']-z['matched']
            assert sum(r[0]+r[1] for r in m)==z['pred']-z['abstains'][k] and m[0][0]+m[1][1]==z['matched_correct'][k]
    assert len(d['groups'])==6 and d['state_checks']>0
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_state.py'))],check=True)
    v=OUT/'AOC01.mp4';st=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',str(v)]))['streams'][0];assert (st['width'],st['height'],int(st['nb_read_frames']))==(960,540,200)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(v),'-f','null','-'],check=True)
    for line in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=line.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: occupancy/empty joint tables, 144 images, seven tests, 200-frame synthetic demo.')
if __name__=='__main__':main()

