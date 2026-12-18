from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/grid-change-flow'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'GCF01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"GCF01 | When a car crosses a grid line",30);tx(32,70,"Two counterfactuals can leave the same unsigned cell changes. Counts alone cannot tell them apart.",17,'#9fcbbe')
    x=42;y=151;z=76
    for j in range(4):
        for k in range(3):d.rectangle((x+j*z,y+k*z,x+(j+1)*z,y+(k+1)*z),outline='#678592',width=2)
    cx=x+z*.55+z*min(1,max(0,(i-35)/95));cy=y+z*1.5;d.rounded_rectangle((cx-24,cy-11,cx+24,cy+11),6,fill='#eab575');tx(42,394,'Same car, neighbouring grid cell',17)
    for j,(label,value) in enumerate([["Whole view","2.07"],["4 x 4 differences","2.06"],["8 x 8 differences","2.43"],["8 x 8 neighbour flow","1.94"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Right: error in the two directional change counts per public frame pair (lower is better).",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'GCF01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

