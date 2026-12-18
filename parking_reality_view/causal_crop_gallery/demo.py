from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/causal-crop-gallery'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'CCG01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"CCG01 | Was a true candidate available yet?",30);tx(32,70,"Replay the first sampled appearance. Shapes at left trace a fictional archive, not a vehicle.",17,'#9fcbbe')
    x=238;tx(38,142,'Observation clock',19);d.line((40,274,383,274),fill='#9ab5b8',width=3);d.rectangle((116,245,x,302),outline='#9ed9c1',width=2);d.line((x,218,x,327),fill='#e9bf83',width=3)
    for j,xx in enumerate((63,153,204,310,357)):
        d.ellipse((xx-5,267,xx+5,278),fill='#f5b99a'if j==3 else '#b0c2c6')
    tx(71,343,'past',17);tx(217,343,'now',17);tx(305,343,'future',17);tx(40,395,'Never borrow a future photograph.',15)
    for j,(label,value) in enumerate([["Queries","1,713"],["True photo in past 90s","365"],["Older than 90s","193"],["Future only / absent","558 / 597"],["Top 1 among all answers","120 / 1,687"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"A gallery can return a nearest result when the correct car was never observed within the permitted window.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'CCG01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

