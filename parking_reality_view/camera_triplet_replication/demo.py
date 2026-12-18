from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/camera-triplet-replication'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'CRP01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"CRP01 | Does the same count rule transfer?",30);tx(32,70,"Nine public cameras, 72 near-time groups. No claim of simultaneous exposure.",17,'#9fcbbe')
    tx(32,117,'Three nearby timestamps',23)
    for j in range(3):
        y=180+69*j;d.rounded_rectangle((34,y,390,y+54),7,outline='#8fc4d1',width=2);tx(45,y+12,'Cam '+str(j+1),17);d.line((145,y+27,359,y+27),fill='#758f99',width=2);x=161+j*43+int(5*math.sin(i/30));d.ellipse((x-5,y+21,x+5,y+31),fill='#a3e8b4');tx(325,y+6,['0','+1','+2'][j],15)
    for j,(label,value) in enumerate([["Count error: S / X","1128 / 1138"],["All three counts right","4 / 5 of 72"],["All counts and locations right","4 / 4 of 72"],["Public F1 at .50: S / X","87.06 / 87.49%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Removing 54 proposals preserved all 4750 location matches but did not improve count error.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'CRP01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

