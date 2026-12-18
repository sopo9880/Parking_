from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/handoff-relative-size'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'HRS01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"HRS01 | Can apparent size link a vehicle?",30);tx(32,70,"Two different cameras change the box size. Compare with nearby historical boxes before ranking.",17,'#9fcbbe')
    tx(40,139,'Exit view',17);tx(239,139,'Arrival view',17)
    for x,ww,h in [(56,110,80),(250,55,46)]:
        d.rectangle((x-10,197,x+ww+15,323),outline='#60838b',width=2);k=5*math.sin(i/25)
        d.rounded_rectangle((x+2,290-h+k,x+ww,288+k),8,fill='#98bcaa',outline='#e6c084',width=3)
    tx(42,360,'Same size in pixels? Not necessarily.',17)
    for j,(label,value) in enumerate([["Scored arrivals","516"],["True exit in 90 seconds","218"],["Raw size: top five","1 / 218"],["Local size: top five","21 / 218"],["Local size: first choice","3 / 516"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Small shortlist gains did not make the first candidate reliable. One intersection; no operational link.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'HRS01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

