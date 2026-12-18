"""Render only invented geometry; not a field image."""
from pathlib import Path
import subprocess,math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
OUT=Path(__file__).resolve().parents[1]/'reports'/'observation-map'
def font(n):
    for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
F,S=font(24),font(16)
def scene(i):
    img=Image.new('RGB',(880,480),'#111b29');d=ImageDraw.Draw(img)
    d.text((27,18),'OM01   |   Which image cells contain visible vehicle area?',font=F,fill='white')
    d.text((27,56),'Invented scene  /  each pane is one 16 x 12 image grid, not a map of parking spaces.',font=S,fill='#a9c3d3')
    x0=2+(i%160)/20;y0=6+1.1*math.sin(i/35);sx=.7*math.sin(i/21)
    for k,(title,xx) in enumerate((('Single mask vote',34),('Three-mask agreement',449))):
        d.text((xx,100),title,font=F,fill='white')
        for y in range(12):
            for x in range(16):
                def detect(delta):
                    return ((x-x0-delta)/2.5)**2+((y-y0)/1.4)**2<1 or (3<=x+delta<6 and 1<=y<=2) or (9<=x+delta<13 and 9<=y<=10)
                votes=sum(detect(z) for z in (0,sx+.65,sx-.65))
                col=('#27a78b' if detect(0) else '#233548') if not k else ('#27a78b' if votes==3 else '#233548' if votes==0 else '#f0b24e')
                x1=xx+23*x;y1=148+21*y;d.rectangle((x1,y1,x1+20,y1+18),fill=col)
        d.text((xx,416),'Green: visible area    Amber: unresolved',font=S,fill='#b4cbd4')
    d.text((30,455),'Synthetic illustration only. Agreement can still miss vehicles in all three masks.',fill='#f5dfae',font=S)
    return img
def main():
    dest=OUT/'OM01.mp4';proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','880x480','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
    for i in range(240):
        f=scene(i);proc.stdin.write(f.tobytes())
        if i==90:f.save(OUT/'OM01.png')
    proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':main()

