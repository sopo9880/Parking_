from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/handoff-time-density'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'HTD01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"HTD01 | Time proximity is not a vehicle match",30);tx(32,70,"Real roundabout camera annotations. Three cameras at a time; each panel repeats in several triplets.",17,'#9fcbbe')
    tx(40,135,'Illustrative event clock',17)
    for k in range(3):
        yy=205+63*k;tx(41,yy-18,'ABC'[k],17);d.line([75,yy,355,yy],fill='#7d979f',width=2)
        for j in [0,1,2,3]:
            xx=75+(j*79+k*47)%275;d.ellipse([xx-4,yy-4,xx+4,yy+4],fill='#efc288')
    xx=75+(i%140)*2;d.line([xx,177,xx,355],fill='#79d4c9',width=2);tx(55,382,'Events alone, no identifying images',15)
    for j,(label,value) in enumerate([["Scored arrivals (repeated)","1,083"],["True 0-12s opportunities","2"],["Distinct target arrivals","1"],["Density proposals / true","900 / 0"],["Strict proposals / true","29 / 0"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"The two true opportunities were the same arrival viewed in two camera triplets.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'HTD01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

