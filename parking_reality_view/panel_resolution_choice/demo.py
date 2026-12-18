from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/panel-resolution-choice'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'PRC01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"PRC01 | Which screen gets the extra pass?",30);tx(32,70,"Field archives and public synthetic triplets are evaluated separately.",17,'#9fcbbe')
    tx(35,123,'One premium pass, three candidate views',15)
    for j in range(3):
        xx=36+j*125;y=195;sel=(i//32)%3==j;d.rounded_rectangle((xx,y,xx+111,y+95),8,outline='#f2be70' if sel else '#8eb3b0',width=4 if sel else 1);tx(xx+9,y+10,'ABC'[j],17)
        for k in range(2+j):d.rectangle((xx+9+21*k,y+49,xx+22+20*k,y+63),fill='#a2c7ba')
    tx(35,355,'A selection can help counts but miss a place.',15)
    for j,(label,value) in enumerate([["Field count error R / S","398 / 321"],["Field point hits R / S","37 / 36 of 45"],["Public F1 R / S","39.64 / 39.35%"],["Field best with truth","253 (oracle)"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"R rotates. S chooses the panel with smaller detected vehicles. Both spend one extra pass.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Field and public measurements are identified separately.',15,'#b4c6c9')
    if i==122:im.save(O/'PRC01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

