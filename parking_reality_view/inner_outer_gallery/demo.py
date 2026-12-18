from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/inner-outer-gallery'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'IOG01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"IOG01 | The middle or the rim?",30);tx(32,70,"Same 768-pixel budget; same fixed encoder; different-camera gallery only.",17,'#9fcbbe')
    tx(35,124,'Equal-area controls',23)
    for idx,(name,col) in enumerate([('Inner half','#e6b76f'),('Outer half','#7fb9cb')]):
        yy=194+115*idx;d.rectangle([45,yy,213,yy+84],fill=col if idx else '#334e59');d.rectangle([73,yy+11,185,yy+73],fill='#334e59' if idx else col);tx(225,yy+22,name,19)
    xx=45+int((i%100)/99*168);d.line((xx,193,xx,279),fill='#ffffff',width=2)
    for j,(label,value) in enumerate([["Central mean, top 5","34 / 123"],["Full crop, top 5","43 / 123"],["Inner half, top 5","42 / 123"],["Outer half, top 5","27 / 123"],["No match but answered","153 / 153"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Independent crops, not independent sites. Conditional scores exclude 153 absent targets.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'IOG01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

