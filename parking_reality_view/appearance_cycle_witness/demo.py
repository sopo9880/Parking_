from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/appearance-cycle-witness'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'ACW01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"ACW01 | Can a third view confirm identity?",30);tx(32,70,"Three mutually nearest appearances can form a perfectly consistent but incorrect cycle.",17,'#9fcbbe')
    pts=[(75,329),(189,176),(315,329)]
    for k in range(3):
        a,b=pts[k],pts[(k+1)%3];d.line((*a,*b),fill='#9bd5bf'if i>18*k else '#526a74',width=3)
    for j,(x,y) in enumerate(pts):
        d.ellipse((x-18,y-18,x+18,y+18),fill=('#b5cfbc','#c8c6b2','#b8babc')[j]);tx(x-14,y+29,'ABC'[j],19)
    tx(39,396,'A closed cycle need not be correct.',17)
    for j,(label,value) in enumerate([["Source-target queries","3,426"],["Full directed agreements","42"],["Unique 3-crop cycles","7"],["All 3 truly same vehicle","0 / 7"],["Correct pair at equal budget","12 vs 22"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"The same appearance encoder serves all cameras. Three agreeing views are not independent proof.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'ACW01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

