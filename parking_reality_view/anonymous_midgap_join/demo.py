from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/anonymous-midgap-join'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'AMJ01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"AMJ01 | A position is not an identity",30);tx(32,70,"Two anonymous fragments meet after a four-second outage. The assignment can decline a match.",17,'#9fcbbe')
    tx(44,133,'Two anonymous routes',17);d.line([(53,271),(342,219)],fill='#7fbfaf',width=4);d.line([(53,215),(342,290)],fill='#bfa17c',width=4);d.rectangle([160,181,237,321],fill='#233c49',outline='#42606b');tx(170,322,'gap',17);j=(i%100)/99;xx=53+289*j
    if xx<160 or xx>237:
        for yy,col in [(271-52*j,'#70d9bf'),(215+75*j,'#f3bd72')]:d.ellipse([xx-6,yy-6,xx+6,yy+6],fill=col)
    tx(45,382,'Known tracklet only on each side',15)
    for j,(label,value) in enumerate([["Scored starts","2,660"],["Noisy: distance joint hits","468"],["Noisy: velocity joint hits","1,223"],["Conservative joint hits","911"],["False links: V to U","21 to 2"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Joint hit: right source fragment AND reconstructed midpoint within 0.5 m.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'AMJ01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

