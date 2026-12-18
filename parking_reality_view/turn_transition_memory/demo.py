from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/turn-transition-memory'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'TTM01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"TTM01 | Where does the next turn go?",30);tx(32,70,"A path seen before is evidence, not a rule about the parking lot.",17,'#9fcbbe')
    for j in range(5):d.line((55+62*j,130,55+62*j,377),fill='#48616a',width=1);d.line((55,130+62*j,303,130+62*j),fill='#48616a',width=1)
    d.line((83,282,208,282,208,219),fill='#a0d5c4',width=5);tx(59,393,'Observed cell-to-cell turns',15)
    for j,(label,value) in enumerate([["Known entry cases","3,966"],["Novel exits among them","466"],["Global top-1 hits","5,051"],["Cell + entry top-1","5,106"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Public trajectory annotations; no road rule, routing permission or CCTV integration inferred.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'TTM01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

