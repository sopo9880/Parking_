from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/tile-age'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'TAR01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"TAR01 | Is one corner older than the rest?",30);tx(32,70,"Synthetic visual only. A reused patch does not necessarily mean the whole camera went stale.",17,'#9fcbbe')
    x=38;y=146;w=151;h=106
    for k in range(4):
        a=x+(k%2)*w;b=y+(k//2)*h;d.rectangle((a,b,a+w-4,b+h-4),outline='#698997',width=2);t=(0 if k==2 and i>65 else i);xx=a+12+int(((t+15*k)%110)*.96);d.rounded_rectangle((xx,b+47,xx+23,b+57),3,fill='#f1be78' if k==2 else '#88c8b3')
    tx(40,388,'One illustrated region stays behind',17)
    for j,(label,value) in enumerate([["Public | exact copy","55.67%"],["Public | recompressed","55.00%"],["Site | exact copy","39.84%"],["Site | recompressed","39.02%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Right: localization rate of the guarded similarity rule. Exact digests missed all re-encoded copies.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'TAR01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

