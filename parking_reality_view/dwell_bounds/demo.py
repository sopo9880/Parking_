from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/dwell-bounds'
def main():
 r=json.loads((O/'measurements.json').read_bytes())['all'];ft=next(Path(v) for v in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(v).exists());fs={i:ImageFont.truetype(str(ft),i) for i in (17,20,24,30)};p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'IDB01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    k=[25,125,250][min(2,i//67)];z=r[str(k)+'/0'];im=Image.new('RGB',(960,540),'#132b40');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=20,c='#e9f0ed'):d.text((x,y),s,font=fs[n],fill=c)
    tx(32,23,'IDB01  |  Between two stopped observations',30);tx(32,83,f'Sampling every {k//25} s   |   reference: 25 Hz numerical trajectories',24,'#9adbbf');d.line((68,206,887,206),fill='#93aaa7',width=3)
    for x,msg in ((80,'Moving'),(290,'Stopped'),(650,'Stopped'),(865,'Moving')):d.ellipse((x-7,199,x+7,213),fill='#e8c675');tx(x-42,232,msg,17)
    tx(271,158,'Could the vehicle have moved in between?',20,'#ebbb9b');tx(35,313,f'Hidden merges excluded by travel check: {z["avoid"]} / {z["merge"]}');tx(35,363,f'Complete low-speed spells of 2 s or more recovered: {z["long_seen"]} / {z["true_long"]}');tx(34,454,'Illustration only. Ideal metric positions and identity are known; this is not measured parking time.',17,'#b4ccd1');
    if i==115:im.save(O/'IDB01.png')
    p.stdin.write(im.tobytes())
 p.stdin.close();assert not p.wait()
if __name__=='__main__':main()

