from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/gallery-separation-audit'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'GSA01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"GSA01 | Can a timestamp look like recognition?",30);tx(32,70,"A local evaluation audit. It does not reproduce or invalidate the published benchmark scores.",17,'#9fcbbe')
    tx(40,152,'Query',17);tx(205,152,'Gallery',17)
    for j in range(3):
        y=205+j*58;d.rounded_rectangle((215,y,338,y+35),4,fill=('#8ea9aa','#91acad','#ae8c72')[j]);tx(230,y+6,('same file','same view','other view')[j],15,'#122d35')
    d.rounded_rectangle((46,216,121,262),5,fill='#8ea9aa');d.line((124,240,210,221+58*((i//65)%3)),fill='#f1c89b',width=3);tx(40,407,'No vehicle appearance was read.',15)
    for j,(label,value) in enumerate([["Official query photographs","1,171"],["Same fingerprint in test","458"],["SHA-confirmed sample","12 / 12"],["Time only, unrestricted top 1","450"],["Time only, other view top 1","0"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Evaluate a cross-camera task on other cameras. Dropping only exact copies is not sufficient.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'GSA01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

