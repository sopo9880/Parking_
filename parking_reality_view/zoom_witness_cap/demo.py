"""Synthetic diagrams, no source pixels, object locations or learned weights."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,subprocess,math
from wstats import OUT
def ft(n):
    for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    s=json.loads((OUT/'summary.json').read_bytes())['groups'];pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','860x480','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'ZWC01.mp4')],stdin=subprocess.PIPE)
    F,S,T=ft(24),ft(18),ft(15)
    for i in range(240):
        im=Image.new('RGB',(860,480),'#102332');d=ImageDraw.Draw(im);d.text((23,17),'ZWC01   |   Let a second view of the same pixels set a limit',font=F,fill='white');d.text((25,68),'Illustration: one additional car appears in both enlarged readings.',font=S,fill='#cbd9de')
        for j in range(2):
            x=24+j*198;d.rectangle((x,130,x+174,286),fill='#253f50');d.text((x+8,136),('Original crop','Flipped crop')[j],font=T,fill='white')
            for k in range(3):
                u=(31,76,129)[k];u=x+(174-u if j else u);y=207+(k%2)*30;d.rounded_rectangle((u-12,y-17,u+12,y+17),radius=5,fill='#6b9c9c')
                if k<2 or i%100>35:d.rectangle((u-16,y-21,u+16,y+21),outline='#eac582' if k<2 else '#60d5a5',width=2)
        d.text((433,127),'Measured error per cell (lower is better)',font=S,fill='white')
        for j,g in enumerate(('cnr','pucpr','ufpr04','day','night')):
            y=173+j*30;d.text((438,y),g.upper(),font=T,fill='#d1e0e3')
            d.text((535,y),f"H {s[g]['H']['cell']:.3f}    B {s[g]['B']['cell']:.3f}    L {s[g]['L']['cell']:.3f}",font=T,fill='#d3ead7')
        d.text((26,353),'H: existing boxes     B: add zoom boxes directly     L: add no more than both sources support',font=T,fill='#edd2ab')
        d.text((25,408),'Two transformed readings share the same image. They are not two independent CCTV cameras.',font=T,fill='#cad6db')
        pr.stdin.write(im.tobytes())
        if i==70:im.save(OUT/'ZWC01.png')
    pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()
