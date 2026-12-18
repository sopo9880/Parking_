from pathlib import Path
import subprocess,math
import numpy as np, cv2
from PIL import Image,ImageDraw,ImageFont
OUT=Path(__file__).resolve().parents[1]/'reports'/'view-change'
def font(n):
 for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
    if Path(p).exists():return ImageFont.truetype(p,n)
 return ImageFont.load_default()
S=font(16);M=font(22)
def bg():
 im=Image.new('RGB',(365,244),'#263a49');d=ImageDraw.Draw(im)
 for j in range(3):
    for i in range(7):
        x=18+48*i;y=14+j*78;d.line((x,y,x-9,y+42),fill='#c8d1ba',width=3);d.rectangle((x+8,y+8,x+28,y+35),outline='#53a89e',width=2)
 for x,y in [(20,18),(338,48),(48,195),(237,191),(165,29),(276,98)]:d.ellipse((x-4,y-4,x+4,y+4),fill='#f5b552')
 return np.asarray(im)
def main():
 a=bg();proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','830x450','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'VC01.mp4')],stdin=subprocess.PIPE)
 for i in range(240):
    u=min(1,i/100);m=cv2.getRotationMatrix2D((182,122),4*u,1.+.03*u);m[:,2]+=[8*u,-7*u];b=cv2.warpAffine(a,m,(365,244))
    if i>=150:
        order=[2,0,1,3];b=np.concatenate([np.array_split(b,4,axis=1)[k] for k in order],axis=1)
    im=Image.new('RGB',(830,450),'#101b28');d=ImageDraw.Draw(im)
    d.text((24,16),'VC01   |   Are the old image coordinates still valid?',font=M,fill='white')
    d.text((24,61),'Left: invented reference. Right: known image transform, then an invalid tile rearrangement.',font=S,fill='#b6cfdd')
    im.paste(Image.fromarray(a),(24,121));im.paste(Image.fromarray(b),(441,121))
    d.text((25,91),'Reference view',font=S,fill='white');d.text((441,91),'Smooth warp' if i<150 else 'No single global warp',font=S,fill='#efc67c')
    d.text((25,388),'Amber landmarks are synthetic. A local match is not sufficient evidence for a whole camera.',font=S,fill='#f2d79a')
    proc.stdin.write(im.tobytes())
    if i==120:im.save(OUT/'VC01.png')
 proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':main()

