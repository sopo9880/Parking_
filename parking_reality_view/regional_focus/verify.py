from pathlib import Path
import json,hashlib,subprocess,sys
from stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/regional-focus'
def main():
 d=json.loads((O/'measurements.json').read_bytes());assert calc(d)==json.loads((O/'summary.json').read_bytes());assert len(d['annotation_hashes'])==9;assert d['checks']==3*sum(z['frames']-z['missing'] for z in d['by'].values());assert sum(z['frames'] for z in d['by'].values())==184
 for src,z in d['by'].items():
    n,b=z['loc']['N'],z['loc']['B'];assert n['hits']==z['retained']+z['lost'] and b['hits']==z['retained']+z['gained'] and n['truth']==sum(z[k] for k in ('lost','retained','gained','neither'));assert all(t['truth']==n['truth'] and t['hits']<=min(t['truth'],t['pred']) for t in z['loc'].values())
    for k,arms in z['alert'].items():
        for a,s in arms.items():assert sum(s[t] for t in ('tp','fp','tn','fn'))==z['frames']*4;assert s['tp']+s['fn']==(z['frames']*2 if a=='B' else 0)
        s=arms['B'];assert s['caught']<=z['lost'] and s['caught']+s['retained_flagged']==s['baseline_hits_flagged'] and s['random4']<=4*z['lost']
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_focus.py')],check=True);v=str(O/'RFQ01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: condition closures, max matching totals, ROI counts, seven tests, 200 decoded frames')
if __name__=='__main__':main()

