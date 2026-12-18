from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/batch-isolation'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'BIS01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"BIS01 | Keep three views apart",30);tx(32,70,"Independent image batches vs a single three-view mosaic; no footage shown.",17,'#9fcbbe')
    tx(35,122,'Same target, different neighbors',17)
    for k in range(3):
        x=36+123*k;y=196;d.rounded_rectangle((x,y,x+110,y+90),9,outline='#c5d9df',width=2,fill='#294b54' if k==0 else ('#4b5268' if i//40%2 else '#4d635c'));tx(x+9,y+9,['target','view B','view C'][k],17);dx=0 if k==0 else int(9*math.sin(i*.1+k));d.rounded_rectangle((x+22+dx,y+47,x+75+dx,y+67),6,fill='#f4c87e' if k==0 else '#9fc6c5')
    tx(36,325,'Independent inputs keep the target stable.',17)
    tx(36,357,'Fewer pixels still cost real detections.',17)
    for j,(label,value) in enumerate([["Public count changed","80 to 0 / 108"],["Site count changed","18 to 0 / 72"],["Public F1, mosaic vs H","59.0 / 52.2%"],["GPU p95, mosaic vs H","26.9 / 27.3 ms"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Decision: isolate if stability matters; do not replace the detector at this resolution.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'BIS01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

