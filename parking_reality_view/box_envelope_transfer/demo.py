from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/box-envelope-transfer'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'BET01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"BET01 | Will the whole vehicle fit?",30);tx(32,70,"A model can locate a car while cutting off part of its annotated box.",17,'#9fcbbe')
    dx=int(16*math.sin(i/32));d.rectangle((85+dx,210,326+dx,345),outline='#f7c882',width=3);d.rectangle((101+dx,218,319+dx,340),outline='#74bdca',width=3);pad=round(18*min(i/65,1));d.rectangle((101+dx-pad,218-pad,319+dx+pad,340+pad),outline='#a7d9a8',width=3);tx(47,373,'Gold: label   Blue: raw   Green: envelope',15)
    for j,(label,value) in enumerate([["Full box inside | raw","33.32%"],["Full box inside | learned","89.90%"],["All cars reached","58.68%"],["Area vs raw","1.18x"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"An uncertainty box covers a detection, not a missed vehicle.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'BET01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

