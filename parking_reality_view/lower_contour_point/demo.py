from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/lower-contour-point'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'LCP01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"LCP01 | The bottom of a visible car",30);tx(32,70,"Image coordinates, not tire contact or a surveyed ground-plane point.",17,'#9fcbbe')
    tx(35,121,'A sloped visible body: box vs silhouette',15)
    dx=int(22*math.sin(i/39));xx=[(65+dx,326),(83+dx,234),(175+dx,182),(264+dx,199),(317+dx,257),(299+dx,289),(155+dx,342)]
    d.rectangle((65+dx,182,317+dx,342),outline='#8ca5b1',width=2);d.polygon(xx,fill='#416774',outline='#b9dacb')
    for x,y,c in [(191+dx,334,'#f2b080'),(161+dx,334,'#b8e28d')]:d.ellipse((x-7,y-7,x+7,y+7),fill=c)
    tx(35,372,'Orange: rectangle. Green: lower contour.',15)
    for j,(label,value) in enumerate([["Annotated / detected","8,250 / 2,888"],["Box anchor inside radius","21.9%"],["Native mask anchor","67.9%"],["Refined mask anchor","71.1%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"With all annotated cars in the denominator, refined-mask success falls to 24.9%.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'LCP01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

