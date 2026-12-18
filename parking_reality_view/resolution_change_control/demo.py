from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/resolution-change-control'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'RCC01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"RCC01 | When the camera scale changes",30);tx(32,70,"Same pixels can yield different counts. This test concerns net count changes, not entries or exits.",17,'#9fcbbe')
    tx(35,123,'Identical scene, switching model scale',15)
    for j in range(2):
        x=38+j*180;d.rectangle((x,195,x+162,285),outline='#99bec0',width=2)
        for k in range(3):
            l=x+12+43*k;d.rounded_rectangle((l,224,l+28,244),4,fill='#89aaa0')
            if j or k<2:d.rectangle((l-2,222,l+30,246),outline='#f0b866',width=2)
        tx(x+8,300,'960' if j==0 else '1344',17)
    tx(35,364,'A count jump need not be a vehicle event.',15)
    for j,(label,value) in enumerate([["False changes, rotation","197 to 137"],["True direction hits","10 to 8 / 16"],["Static-scale false jumps","146 of 192"],["Maximum drift, adaptive","6 vehicles"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Using a like-for-like change can disagree with the current displayed snapshot.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Field and public tests are labeled in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'RCC01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

