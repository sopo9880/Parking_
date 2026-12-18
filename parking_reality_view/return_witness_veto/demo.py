from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/return-witness-veto'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'RWV01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"RWV01 | Wait for return",30);tx(32,70,"Can a nearby reappearance veto an apparent exit?",17,'#9fcbbe')
    d.rectangle((42,130,360,380),outline='#83b9b2',width=3);tx(57,143,'Camera view',15);t=i%100
    if t<35 or t>=72:
        x=260+min(t,35)*2;d.rounded_rectangle((x-16,240,x+16,258),4,fill='#a0dbc5')
    if t>=35:d.ellipse((311,231,350,270),outline='#e5bc75',width=2)
    tx(55,345,'visible' if t<35 else ('waiting' if t<72 else 'visible again'),17,'#c8e5d5')
    for j,(label,value) in enumerate([["False exits: short","120 to 16"],["False exits: long","113 to 113"],["False exits: mixed","113 to 61"],["Mixed precision","60.23%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"No return by the deadline is not proof that the vehicle left.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'RWV01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

