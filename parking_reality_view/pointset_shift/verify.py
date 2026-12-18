import json,hashlib,subprocess,sys
from pathlib import Path
from ps_stats import calc
P=Path(__file__).resolve().parent;O=P.parent/'reports/pointset-shift'
def main():
 d=json.loads((O/'measurements.json').read_bytes());r=json.loads((O/'summary.json').read_bytes());assert r==calc(d) and len(d['scenes'])==12
 checks=0
 for s in d['scenes'].values():
    for arm,tab in s.items():
        for k,v in tab.items():
            assert v['pairs']>=v['ans']>=v['ok']+v['bad'] and v['ans']>=v['large'] and v['j32']>=v['j32ok'] and v['mv']>=v['mvok'] and v['sl']>=v['slok']
            assert v['pairs']==tab['Z']['pairs'] and v['mv']==tab['Z']['mv'] and v['sl']==tab['Z']['sl']
        assert tab['Z']['ans']==tab['Z']['pairs']
        if arm=='D':assert tab['Z']['sl']==0
 assert d['distance_checks']>10000 and not d['field']['has_reference'] and d['field']['panels']==3
 for n,h in json.loads((O/'method-seal.json').read_bytes())['code'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h
 for line in (O/'sha256sums.txt').read_text().splitlines():
    h,n=line.split('  ',1);assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
 subprocess.run([sys.executable,'-B',str(P/'test_shift.py')],check=True);v=str(O/'PSC01.mp4');j=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-of','json',v]))['streams'][0];assert(j['width'],j['height'],int(j['nb_read_frames']))==(960,540,200);subprocess.run(['ffmpeg','-v','error','-xerror','-i',v,'-f','null','-'],check=True);print('OK: public aggregate recomputation, seven geometric tests, 200-frame decode.')
if __name__=='__main__':main()

