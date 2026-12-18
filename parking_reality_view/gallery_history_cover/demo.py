from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/gallery-history-cover'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'GHC01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"GHC01 | Choose three reference views",30);tx(32,70,"Earlier images select the gallery; later images evaluate it.",17,'#9fcbbe')
    for j in range(12):
        x=56+26*j;col='#a5dfc5' if j in (0,5,11) else '#63818a';d.line((x,230,x,257),fill=col,width=5)
    d.line((52,245,354,245),fill='#9fbab2');tx(54,166,'12 historical observations',19);tx(54,291,'Keep an early, middle, late view',15)
    for j,(label,value) in enumerate([["First three","75 / 108"],["Three across time","93 / 108"],["Minimax cover","91 / 108"],["All twelve","104 / 108"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Public unknowns mistakenly accepted: 0, 0, 2, 2 respectively.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'GHC01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

