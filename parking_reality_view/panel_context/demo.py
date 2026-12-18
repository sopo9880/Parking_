from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/panel-context'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'PXC01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"PXC01 | One unchanged panel, different detections",30);tx(32,70,"Only the neighbouring views change. The target square on the left stays pixel-identical.",17,'#9fcbbe')
    x=42;y=144;a=154;b=104
    for k in range(4):
        xx=x+(k%2)*a;yy=y+(k//2)*b;col=('#2e6271' if k==0 else '#486156' if (i//45+k)%2 else '#5b5262') if k<3 else '#424e52';d.rectangle((xx,yy,xx+a-3,yy+b-3),fill=col,outline='#adc6be')
        if k<3:
            off=29 if k==0 else 14+((i//45)*19)%57;d.rounded_rectangle((xx+off,yy+38,xx+off+43,yy+57),4,fill='#f2ca84')
    tx(42,381,'Upper left: same source pixels',17)
    for j,(label,value) in enumerate([["Full 960 input","78.46%"],["Own 480 input","48.53%"],["One tile on gray","59.89%"],["Three-tile mosaic","58.97%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Right: vehicle box F1 at IoU 0.50. The mosaic is simulated; these are not synchronized views.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'PXC01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

