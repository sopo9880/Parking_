"""Synthetic rectangular context demonstration, no photographs or masks from the experiment."""
from pathlib import Path
import cv2,numpy as np,subprocess
from PIL import Image,ImageDraw,ImageFont
from halo import paired
OUT=Path(__file__).resolve().parents[1]/'reports/context-halo'
def font(n):
    for f in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(f).exists():return ImageFont.truetype(f,n)
    return ImageFont.load_default()
def main():
    pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','830x450','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'CH01.mp4')],stdin=subprocess.PIPE)
    F=font(23);S=font(17);T=font(14)
    for i in range(240):
        src=Image.new('RGB',(300,164),'#203b4b');dr=ImageDraw.Draw(src)
        for x in range(-40,340,42):dr.line((x,18,x-20,150),fill='#94a99d',width=2)
        for x,y,c in [(31,28,'#efb553'),(105,90,'#5da3e3'),(235,88,'#a787c9'),(193-int(25*np.sin(i/42)),49,'#4bcdab')]:
            dr.rounded_rectangle((x,y,x+37,y+20),radius=5,fill=c);dr.rectangle((x+10,y+4,x+22,y+16),fill='#19374c');dr.line((x+31,y+4,x+31,y+16),fill='#f4eee0',width=2)
        f=np.array(src);n=(47,20,214,138);w=(12,4,277,155)
        im=Image.new('RGB',(830,450),'#0e1d2b');d=ImageDraw.Draw(im)
        d.text((25,17),'CH01   |   Does the scene outside the crop matter?',font=F,fill='white')
        d.text((25,62),'Both inputs have the same size. Cyan marks the untouched inner rectangle.',font=S,fill='#bbd3dd')
        for l,k,label in ((22,'C','C: replicate the inner edge'),(433,'W','W: use real surrounding pixels')):
            d.text((l,111),label,font=S,fill='#e5edee');v=paired(f,n,w,k);im.paste(Image.fromarray(cv2.resize(v,(375,215),interpolation=cv2.INTER_NEAREST)),(l,145))
            xa=375/(w[2]-w[0]);ya=215/(w[3]-w[1]);d.rectangle((l+(n[0]-w[0])*xa,145+(n[1]-w[1])*ya,l+(n[2]-w[0])*xa,145+(n[3]-w[1])*ya),outline='#74f4e5',width=2)
        d.text((25,382),'Objects may cross the inner edge. Replication changes both context and visible car pixels.',font=S,fill='#ebb77a')
        d.text((25,416),'Synthetic illustration only; these are not the measured vehicles or detector outputs.',font=T,fill='#a4bbc6')
        pr.stdin.write(im.tobytes())
        if i==90:im.save(OUT/'CH01.png')
    pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

