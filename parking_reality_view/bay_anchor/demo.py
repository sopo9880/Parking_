"""No image or coordinates from any dataset. Synthetic geometry only."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import math,subprocess
OUT=Path(__file__).resolve().parents[1]/'reports/bay-anchor'
def ft(n):
    for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','830x450','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'APX01.mp4')],stdin=subprocess.PIPE)
    F,S=ft(23),ft(17)
    for i in range(240):
        im=Image.new('RGB',(830,450),'#10212e');d=ImageDraw.Draw(im);d.text((24,15),'APX01   |   Can a parked vehicle point to its bay?',font=F,fill='white')
        d.text((25,60),'Left: only the vehicle is available to the estimator. Right: the bay is revealed for scoring.',font=S,fill='#c4d2da')
        z=.5+.5*math.sin(2*math.pi*i/240)
        for side in (0,1):
            l=30+side*410;d.rectangle((l,136,l+347,333),fill='#283a48')
            if side:
                for k in range(3):
                    x=l-8+99*k;d.polygon([(x+42,151),(x+127,151),(x+157,312),(x+34,312)],outline='#edc477',width=3)
            x=l+158;y=190;d.polygon([(x-19,y+9),(x+17,y-8),(x+57,y+31),(x+48,y+60),(x,y+71),(x-24,y+42)],fill='#53b9a4')
            for xx,yy,c in ((x+15,y+28,'#cecde7'),(x+15+18*z,y+28+47*z,'#ffd36b')):
                d.ellipse((xx-5,yy-5,xx+5,yy+5),fill=c)
        d.text((24,369),'A dot in a neighboring or overlapping polygon is not an unambiguous correct assignment.',font=S,fill='#ecc98c')
        d.text((25,408),'Invented sample; animated offsets are illustrative, not a prediction from the fitted model.',font=S,fill='#b3c4ce');pr.stdin.write(im.tobytes())
        if i==100:im.save(OUT/'APX01.png')
    pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

