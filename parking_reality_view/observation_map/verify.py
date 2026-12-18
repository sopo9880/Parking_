from pathlib import Path
import json,hashlib,subprocess,sys
from summarize import summarize,OUT
def main():
    s=json.loads((OUT/'summary.json').read_bytes());assert s==summarize(json.loads((OUT/'counts.json').read_bytes()))
    for a in ('CNR','NDIS','Dev'):
        v=s[a];assert 0<=v['known']<=v['cells'] and v['errors']['M']>=v['errors']['D']
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('test_om.py'))],check=True)
    p=OUT/'OM01.mp4'
    cmd=['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height','-of','json',str(p)]
    a=json.loads(subprocess.check_output(cmd))['streams'][0];assert (int(a['nb_read_frames']),a['width'],a['height'])==(240,880,480)
    subprocess.run(['ffmpeg','-loglevel','error','-xerror','-i',str(p),'-f','null','-'],check=True)
    for line in (OUT/'sha256sums.txt').read_text().splitlines():
        h,n=line.split('  ',1);assert hashlib.sha256((OUT/n).read_bytes()).hexdigest()==h,n
    print('OK: independent aggregate rebuild, checksums and full 240 frames.')
if __name__=='__main__':main()

