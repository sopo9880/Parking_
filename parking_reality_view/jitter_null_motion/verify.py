import json,hashlib,subprocess,sys
from pathlib import Path
from jm_stats import calc
P=Path(__file__).resolve().parent;OUT=P.parent/'reports/jitter-null-motion'
def main():
 d=json.loads((OUT/'measurements.json').read_bytes());assert calc(d)==json.loads((OUT/'summary.json').read_bytes());ns=0;st=d['field'];assert st['ground_truth_available'] is False and st['panels']==3 and st['ticks_per_panel']==2901 and st['pooled_reports']['C']==st['pooled_reports']['Q']
 for ss in d['scenes'].values():
    for s in ss.values():
        assert .05<=s['noise'][0] and 0<=s['noise'][1]<=.9 and s['C']['raw']==s['Q']['raw']
        for k in 'UFICQ':
            z=s[k];assert z['raw']>=z['reports']==z['hits']+z['false_slow']+z['over5'] and z['false_slow']<=s['slow'] and z['hits']+z['over5']<=s['moving'];ns+=z['reports']
 assert ns==d['checks'] and d['budgets']>500
 for n,h in json.loads((OUT/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (OUT/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_null.py')],check=True);v=str(OUT/'JNM01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: public paired accounting, unlabeled field diagnostics, six tests including independent likelihood ratio, 200-frame decode.')
if __name__=='__main__':main()
