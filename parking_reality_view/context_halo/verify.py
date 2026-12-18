import json,hashlib,subprocess,sys
from pathlib import Path
from stats_ch import summary,OUT
def run():
    d=json.loads((OUT/'counts.json').read_bytes());s=summary(d);assert s==json.loads((OUT/'summary.json').read_bytes())
    total=s['NDIS']['frames']+s['CNR']['frames']+s['UFPR05']['frames']
    assert s['NDIS']['frames']==142 and d['cardinality']==6*total+2*142 and d['max_COCO_error']<1e-9
    for g in ('NDIS','day','night','CNR','UFPR05'):
        a=s[g];t=a['table'];assert t['W']['seam_tp']-t['C']['seam_tp']==a['edge_gain']-a['edge_loss']
        for r in t.values():
            assert round(200*r['mask_tp']/(r['proposals']+a['gt']),4)==r['mask_F1']
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_halo.py'))],check=True)
    f=OUT/'CH01.mp4';v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(f)]))['streams'][0]
    assert (int(v['nb_read_frames']),v['width'],v['height'])==(240,830,450)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(f),'-f','null','-'],check=True)
    for l in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK: independent counts, six geometric checks, 240 frames, digests.')
if __name__=='__main__':run()

