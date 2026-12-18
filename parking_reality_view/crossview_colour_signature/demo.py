from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/crossview-colour-signature'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'CCS01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"CCS01 | Does coarse paint colour transfer?",30);tx(32,70,"Real public crops provided the measurements; the schematic contains only invented colours and shapes.",17,'#9fcbbe')
    tx(40,139,'One query',17);tx(215,139,'Other camera',17)
    for j,(x,y,c) in enumerate([(63,233,'#809c9d'),(245,189,'#89a7aa'),(245,255,'#7a989a'),(245,321,'#829fa4')]):
        d.rounded_rectangle((x,y,x+80,y+36),9,fill=c,outline='#d2d8bd',width=2)
        if j:d.line((145,253,x,y+18),fill='#698787',width=1+(int(i//25)%3==j-1))
    tx(40,396,'Several vehicles look alike at 12 x 8.',15)
    for j,(label,value) in enumerate([["Held-out vehicles","213"],["Queries across cameras","1,713"],["Correct ID available","1,116"],["Mean RGB: top five","149"],["Corrected colour: top five","145"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Colour beats chance but cannot certify identity. The correct candidate was absent in 597 queries.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'CCS01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

