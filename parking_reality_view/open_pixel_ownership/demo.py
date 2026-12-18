from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/open-pixel-ownership'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'OPP01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"OPP01 | Let neither be an answer",30);tx(32,70,"Two candidate cars, three possible labels: car A, car B, or neither.",17,'#9fcbbe')
    tx(35,128,'Three labels in one patch',19)
    d.rounded_rectangle([50,208,218,304],radius=20,fill='#447986');d.rounded_rectangle([173,240,346,328],radius=26,fill='#bd8749');d.rectangle([102,193,272,342],outline='#a6c9c2',width=2)
    pt=[(145,248,'A'),(230,275,'B'),(146,318,'Neither')][(i//32)%3];d.ellipse([pt[0]-6,pt[1]-6,pt[0]+6,pt[1]+6],fill='white');tx(40,375,'Sample: '+pt[2],23,'#c4ddc8')
    for j,(label,value) in enumerate([["Single-mask overall","83.35%"],["Three-class overall","86.76%"],["Neither falsely claimed","36.51% to 26.81%"],["Owner precision","87.75%"],["Camera groups improved","8 / 8"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"947 jointly matched pairs. 87.75% precision is below the pre-specified 95% gate.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'OPP01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

