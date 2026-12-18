from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/backbone-view-groups'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'BVG01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"BVG01 | Which views belong together?",30);tx(32,70,"A detector backbone describes similarity; similarity does not prove a source.",17,'#9fcbbe')
    colors=['#8dd6c1','#a9c8e2','#e1ba87'];pts=[(86,185),(128,212),(87,252),(190,221),(213,266),(230,203),(287,261),(333,284),(302,320)]
    for j,(x,y) in enumerate(pts):
        if j%3 and i>j*10:d.line((*pts[j-1],x,y),fill=colors[j//3],width=2)
        d.ellipse((x-7,y-7,x+7,y+7),fill=colors[j//3])
    tx(60,365,'Synthetic source groups',15)
    for j,(label,value) in enumerate([["Public: ORB recovery","138 / 396"],["Public: spatial pooled","211 / 396"],["Its wrong pairs","36"],["Strict grouping","87 / 396"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Strict grouping avoided wrong pairs but split 6 public source groups into 13.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'BVG01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

