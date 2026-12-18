"""Synthetic scheduler illustration, not a trace of measured GPU timings."""
from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
OUT=Path(__file__).resolve().parents[1]/'reports/triple-batch'
def font(n):
    for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','830x450','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'TB01.mp4')],stdin=subprocess.PIPE)
    F,S=font(25),font(16)
    for i in range(240):
        im=Image.new('RGB',(830,450),'#0c1928');d=ImageDraw.Draw(im);d.text((23,15),'TB01   |   Three views, one GPU call?',font=F,fill='white')
        d.text((23,60),'Same three synthetic inputs. Left: send separately. Right: a shared tensor shape.',font=S,fill='#c5d7de')
        u=(i%120)/119
        for col in range(2):
            l=45+col*412
            d.text((l,100),'Serial / rectangular' if not col else 'Batch / square',font=S,fill='white')
            for j,(w,h,c) in enumerate(((95,55,'#36b4a8'),(106,44,'#568aca'),(108,36,'#d5a25f'))):
                x=l+j*111;y=167
                d.rectangle((x,y,x+100,y+(90 if col else h)),fill='#334052',outline='#758699',width=2)
                y1=y+(90-h)//2 if col else y
                d.rectangle((x+3,y1+2,x+97,y1+h-2),fill=c)
                d.rounded_rectangle((x+26,y1+h//2-6,x+60,y1+h//2+7),4,fill='#eff2df')
                if (u>=(j+1)/3 if not col else u>=.57):d.text((x+40,280),'OK',font=S,fill='#6ee4c0')
            d.text((l,330),'Each input may use less padding.' if not col else 'One shape can change model outputs.',font=S,fill='#e1cf9c')
        d.text((24,392),'Padding is illustrated. The timing animation is schematic, not benchmark data.',font=S,fill='#a5bece');pr.stdin.write(im.tobytes())
        if i==88:im.save(OUT/'TB01.png')
    pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

