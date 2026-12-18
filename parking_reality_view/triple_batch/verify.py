import json,hashlib,sys,subprocess
from pathlib import Path
from tb_stats import summary,OUT,quant,quant_spec
def run():
    d=json.loads((OUT/'counts.json').read_bytes());r=summary(d);assert r==json.loads((OUT/'summary.json').read_bytes())
    for k in ('hom','mix'):
        c=d['counts'][k];assert c['frames']+d['missing'].get(k,0)==90
        for z in ('QB','SA','SQ'):
            u,v=z;assert c[z+'gain']-c[z+'loss']==c[v]['mask']-c[u]['mask']
        for u in 'SQBA':
            assert sum(d['shapes'][k][u].values())==90
            for tag,s in d['timing'][k][u].items():assert s[0]==90 and 0<s[2]<=s[3] and s[2]-.001<=quant(s)<=s[3]+.001
    assert d['independent_matching']==180*3+8*(r['hom']['frames']+r['mix']['frames'])
    assert quant(quant_spec([0,1,2,3],.95))==2.85
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_batch.py'))],check=True)
    f=OUT/'TB01.mp4';v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(f)]))['streams'][0];assert (int(v['nb_read_frames']),v['width'],v['height'])==(240,830,450)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(f),'-f','null','-'],check=True)
    for l in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: aggregate detection and mask totals, quantile brackets, six tests, 240 decoded frames.')
if __name__=='__main__':run()

