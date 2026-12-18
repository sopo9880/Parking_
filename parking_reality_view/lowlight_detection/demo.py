from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/lowlight-detection'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'LLD01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"LLD01 | Do brighter night images improve detection?",30);tx(32,70,"Real GPU inference on public day/night photos. The graphic is an illustration, not a training image.",17,'#9fcbbe')
    tx(39,145,'Illustrative lightness levels',17)
    for j in range(3):
        x=48+j*112;v=int(38+j*35+13*math.sin(i/28));d.rectangle((x,207,x+92,321),fill=(v,v+3,v+9));d.rounded_rectangle((x+15,252,x+76,279),8,fill=(v+20,v+23,v+28))
    tx(44,380,'Visibility is not a localization score.',17)
    for j,(label,value) in enumerate([["Original","73.44%"],["Global gamma","73.67%"],["Local contrast","75.27%"],["Shadows only","73.87%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Right: nighttime vehicle box F1 at IoU 0.50, from 30 photos and 725 annotations.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'LLD01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

