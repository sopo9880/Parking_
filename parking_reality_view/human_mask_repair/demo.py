from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/human-mask-repair'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'HMR01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"HMR01 | A byte spent on a boundary",30);tx(32,70,"Can partial per-instance corrections survive comparison with human outlines?",17,'#9fcbbe')
    d.rectangle((50,138,365,367),outline='#7fa7aa',width=2)
    for j in range(12):
        x=67+(j%4)*71;y=163+(j//4)*60;c='#97d9be'if j<=((i//10)%12)else '#b8a58d';d.rounded_rectangle((x,y,x+46,y+27),7,fill=c)
    tx(58,389,'Sketch: selected repairs',16 if False else 15)
    for j,(label,value) in enumerate([["Box clip only","64.28%"],["Stream order","67.96%"],["Gain per byte","71.40%"],["Original masks","73.58%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Human-mask F1 at IoU .75; 142 annotated public images. Original masks also used fewer bytes than D.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'HMR01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

