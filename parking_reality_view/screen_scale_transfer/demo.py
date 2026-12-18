from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/screen-scale-transfer'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'SST01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"SST01 | Public gains did not transfer",30);tx(32,70,"Archived field count and limited point checks; only anonymous aggregates and synthetic bars.",17,'#9fcbbe')
    tx(35,123,'Three panels, not one facility total',17)
    for j,(base,high) in enumerate([(198,101),(78,250),(83,140)]):
        y=184+j*64;tx(34,y,'ABC'[j],17);k=min(1,i/85)
        d.rectangle((74,y,75+base*.92,y+11),fill='#a2bdac');d.rectangle((74,y+18,75+high*.92*k,y+29),fill='#f2b773')
    tx(35,396,'Count error: 960 green / 1344 orange',15)
    for j,(label,value) in enumerate([["Count MAE, 960 vs 1344","1.27 / 1.74"],["Unchanged-count flips","137 / 165"],["20 px point hits","36 / 38 of 45"],["All three counts exact","0 / 1 of 94"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Better support for two positive locations is not better counting on three screens.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right are aggregate checks on archived field screens.',15,'#b4c6c9')
    if i==122:im.save(O/'SST01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

