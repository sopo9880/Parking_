from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/audit-sampling'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'FAS01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"FAS01 | Which 18 moments should be audited?",30);tx(32,70,"18 reviews from a historical 94-moment, three-panel evaluation. Lower estimation error is better.",17,'#9fcbbe')
    tx(41,141,'Illustration: limited reviewer budget',17)
    for j in range(90):
        x=42+(j%15)*22;y=207+(j//15)*26;on=j%5==i//40%5;d.ellipse((x,y,x+12,y+12),fill='#e7b474' if on else '#42646e')
    tx(42,402,'Orange circles = selected moments',17)
    for j,(label,value) in enumerate([["Uniform random","0.0723"],["Equal across thirds","0.0721"],["Favor high spread","0.0843"],["Regular, random start","0.0730"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"The target is the mean detector error, not an improved vehicle count. No site frames shown.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'FAS01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

