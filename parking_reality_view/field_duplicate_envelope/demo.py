from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/field-duplicate-envelope'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'FDE01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"FDE01 | Grouping is not a count bound",30);tx(32,70,"These are aggregate measurements on archived field observations, not a live feed.",17,'#9fcbbe')
    tx(48,190,'Grouped to raw',19);d.line((65,280,330,280),fill='#496b70',width=3);d.rectangle((102,265,210,295),outline='#92d6bb',width=3);x=270+int(13*math.sin(i/23));d.ellipse((x-6,274,x+6,286),fill='#e9b37b');tx(47,364,'Gold: example truth outside the range',15)
    for j,(label,value) in enumerate([["Count error sum","359 to 313"],["Locations at 20px","36 / 45"],["Within range | panels","128 / 282"],["All three in range","1 / 94"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"An unseen vehicle can put the true count above both display choices.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Right-hand values are anonymous field aggregates.',15,'#b4c6c9')
    if i==122:im.save(O/'FDE01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

