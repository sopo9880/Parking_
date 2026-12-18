from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/viewport-exit-evidence'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'VEX01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"VEX01 | When a track disappears",30);tx(32,70,"Same four observations, then silence. Two possible futures.",17,'#9fcbbe')
    d.rectangle((40,135,359,390),outline='#83b9b2',width=3);tx(55,147,'Virtual camera frame',15);x=80+min(i,95)*2.5;y=275
    for j in range(4):
        z=x-j*14;d.ellipse((z-4,y-4,z+4,y+4),fill='#a8e2cc')
    if i>95:
        t=min(1,(i-95)/70);d.line((x,y,x+74*t,y-41*t),fill='#e9c787',width=3);d.line((x,y,x+12*t,y+38*t),fill='#90b7eb',width=3)
    tx(55,352,'Observed history',15,'#a8e2cc')
    for j,(label,value) in enumerate([["True exits in source","140"],["Base precision (G)","92.09%"],["Hard precision (G)","45.02%"],["Hard recall (G)","74.29%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Camera-frame exit is not facility departure. Do not subtract a vehicle.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'VEX01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

