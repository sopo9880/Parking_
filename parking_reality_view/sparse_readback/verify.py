import json,sys,subprocess,hashlib
from pathlib import Path
from rb_stats import summary,OUT
def run():
    d=json.loads((OUT/'counts.json').read_bytes());s=summary(d);assert s==json.loads((OUT/'summary.json').read_bytes())
    cats=('CNR','day','night','UFPR05');assert sum(s[k]['frames'] for k in cats)==120 and sum(s[k]['raw'] for k in cats)*2==d['checked_mask_pairs'] and d['cardinality']==3*(120-sum(d['missing'].values()))
    for g in (*cats,'NDIS'):
        a=s[g];assert a['past_compared']==a['frames']
        for k in 'FRG':
            v=a['methods'][k];assert v['bytes']<=a['methods']['F']['bytes'] and 0<=v['diff_masks']<=v['diff_pixels'] and v['p']>=v['tp']
            if v['diff_masks']==0:assert v['f1']==a['methods']['F']['f1']
    assert d['max_error']<1e-9
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_rb.py'))],check=True)
    f=OUT/'RBK01.mp4';v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(f)]))['streams'][0];assert (int(v['nb_read_frames']),v['width'],v['height'])==(240,830,450)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(f),'-f','null','-'],check=True)
    for l in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=l.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h
    print('OK quantile brackets, byte/xor ledger, six tests and full 240-frame decode.')
if __name__=='__main__':run()

