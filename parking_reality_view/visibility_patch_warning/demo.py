from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/visibility-patch-warning'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'VPW01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"VPW01 | Covered does not mean vacant",30);tx(32,70,"Both synthetic occluders hide the same region; only one loses local texture.",17,'#9fcbbe')
    tx(34,117,'Synthetic parking thumbnail',23)
    for j in range(4):
        for k in range(6):
            x=40+54*k;y=180+50*j;d.rectangle((x,y,x+45,y+38),outline='#9ab8bf',width=1)
            if (j+k)%3!=0:d.rounded_rectangle((x+6,y+9,x+35,y+29),3,fill='#c6936b')
    d.rectangle((145,223,291,300),fill='#8e9291')
    if i>=95:
        for j in range(10):d.line((147+14*j,224,160+14*j,298),fill='#bfcac6',width=3)
    tx(40,405,'Smooth cover' if i<95 else 'Patterned cover',19)
    for j,(label,value) in enumerate([["Smooth: affected tiles found","857 / 864"],["Patterned: affected tiles found","10 / 864"],["Hidden car centres: smooth","101 / 101"],["Hidden car centres: patterned","0 / 101"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Do not convert a missing warning into evidence that the space is visible or vacant.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'VPW01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

