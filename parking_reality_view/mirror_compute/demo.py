from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/mirror-compute'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'MRC01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"MRC01 | Spend the same pixels once or twice?",30);tx(32,70,"Two reflected 960 passes vs a single 1344 pass on the same 192 public images.",17,'#9fcbbe')
    tx(35,123,'Original and reflected detections',17)
    for j in range(2):
        y=186+j*86;d.rectangle((35,y,385,y+68),fill='#30505b',outline='#8daeb8')
        loc=[33,95,164,230] if j==0 else [230,164,95,33]
        for k in loc:
            b=30+k+(int(7*math.sin(i*.04)) if k==164 else 0);d.rounded_rectangle((b,y+25,b+33,y+48),5,fill='#abc5bd')
            if (j,k)!=(0,164):d.rectangle((b-2,y+22,b+36,y+51),outline='#eacb76',width=2)
    tx(35,373,'Map the reflected boxes back before union.',15)
    for j,(label,value) in enumerate([["Baseline F1 at .50","35.91%"],["Mirror union F1","39.37%"],["Single high-res F1","46.74%"],["GPU p95, union vs high","40.9 / 24.9 ms"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"More detections are not always the best use of the same input-pixel budget.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'MRC01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

