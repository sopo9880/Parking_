from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
from wire import simulate
OUT=Path(__file__).resolve().parents[1]/'reports'/'map-refresh'
def font(n):
 for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
    if Path(p).exists():return ImageFont.truetype(p,n)
 return ImageFont.load_default()
S=font(16);M=font(21);B=font(28)
def main():
 seq=[]
 for t in range(30):
    seq.append([1 if ((j%16-3-t%10)/2.4)**2+((j//16-6)/1.8)**2<1 or (j%16 in (3,4,9) and j//16 in (2,3)) else 2 if (j%16==(5+t%10) and j//16==6) else 0 for j in range(192)])
 views=list(simulate(seq,'synthetic','M','burst'));colors=['#203449','#3bc2a7','#eabe5b','#596474']
 proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','880x480','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'MR01.mp4')],stdin=subprocess.PIPE)
 for i in range(240):
    t=i//8;v=views[t];im=Image.new('RGB',(880,480),'#111c29');d=ImageDraw.Draw(im)
    d.text((26,13),'MR01   |   What survives a missing map update?',font=B,fill='white')
    d.text((26,62),'Illustrative packet sequence. Gray means no recent evidence, not empty space.',font=S,fill='#afc7d7')
    for a,x,txt in [(seq[t],28,'Current inferred map'),(v[1],465,'Remote view | 20 bytes per update')]:
        d.text((x,111),txt,font=M,fill='white')
        for j,state in enumerate(a):
            xx=x+j%16*23;yy=155+j//16*20;d.rectangle((xx,yy,xx+20,yy+17),fill=colors[state])
    d.text((28,416),f'Observation {t:02d}:  '+('packet received' if v[2][1] else 'packet missing'),font=M,fill='white' if v[2][1] else '#fa9c80')
    d.text((28,452),'Synthetic scene; not a real network or real-time camera experiment.',font=S,fill='#adc1d0')
    proc.stdin.write(im.tobytes())
    if i==62:im.save(OUT/'MR01.png')
 proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':main()

