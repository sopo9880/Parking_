from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/error-review-replication'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'ERR01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"ERR01 | Did the review rule travel?",30);tx(32,70,"The same review budget across previously unseen public camera views.",17,'#9fcbbe')
    tx(56,185,'Unmatched boxes found',19);t=min(1,i/65);d.rectangle((61,241,61+int(300*t),264),fill='#93c6bf');d.rectangle((61,283,61+int(178*t),306),fill='#e1b67b');tx(60,353,'Blue: confidence   Gold: learned appearance',15)
    for j,(label,value) in enumerate([["Original confidence","91 / 238"],["Pooled crop model","54 / 238"],["Two models averaged","58 / 238"],["Review budget","569 boxes"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"The small two-camera gain reversed under external evaluation.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'ERR01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

