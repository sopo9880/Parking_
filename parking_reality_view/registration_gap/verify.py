from pathlib import Path
import json,hashlib,subprocess,sys
from rg_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/registration-gap'
def main():
 d=json.loads((O/'measurements.json').read_bytes());s=json.loads((O/'summary.json').read_bytes());assert calc(d)==s and d['checks']==1818;assert d['newlarge']<=d['new']
 for g,(n,k) in dict(setup=(396,864),later=(180,360),shift=(18,0)).items():
    for label,v in d['counts'][g].items():
        assert v['n']==(n if label=='pos' else k) and all(0<=v[z]<=v['n'] for z in 'OSIA');assert v['addAI']-v['loseIA']==v['A']-v['I'] and v['addSO']-v['loseOS']==v['S']-v['O'];assert v['large']<=v['A']
 assert d['new']==sum(d['counts'][g]['pos']['addAI'] for g in ['setup','later'])
 for n,h in d['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_rg.py')],check=True);v=str(O/'RGD01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: 1818 pair outcomes and cross-tab differences; six tests and 200 frames')
if __name__=='__main__':main()

