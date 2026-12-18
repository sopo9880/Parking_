from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
OUT=Path(__file__).resolve().parents[1]/'reports/sparse-readback'
def ft(n):
    for v in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(v).exists():return ImageFont.truetype(v,n)
    return ImageFont.load_default()
def main():
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','830x450','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'RBK01.mp4')],stdin=subprocess.PIPE)
    F,S=ft(24),ft(16)
    for i in range(240):
        im=Image.new('RGB',(830,450),'#10212c');d=ImageDraw.Draw(im)
        d.text((24,17),'RBK01   |   Move the vehicle mask, not the whole image',font=F,fill='white')
        d.text((24,61),'Synthetic mask layers. The same pixels can be copied as full frames or tight windows.',font=S,fill='#bcd3ca')
        for c in range(2):
            l=23+c*415;d.text((l,107),'F: dense transfer' if c==0 else 'R/G: crop for transfer',font=S,fill='white')
            d.rectangle((l,147,l+357,322),outline='#638499',fill='#182a39',width=2)
            for j,(x,y) in enumerate(((18,17),(73,31),(132,44),(188,53),(246,74),(293,91))):
                k=(i//35)%6;col='#3cd2ad' if j==k else '#5f7982'
                d.rounded_rectangle((l+x,147+y,l+x+37,147+y+21),radius=6,fill=col)
                if j==k and c:d.rectangle((l+x-3,147+y-3,l+x+40,147+y+24),outline='#f3c66c',width=3)
            if c==0:d.rectangle((l+2,149,l+355,320),outline='#f3c66c',width=3)
        d.text((23,358),'Gold = region copied for one instance; green = positive pixels. Data contain no real imagery.',font=S,fill='#efd292')
        d.text((24,407),'Grouping four masks limits peak allocation; it need not minimize latency.',font=S,fill='#a7c2c9')
        proc.stdin.write(im.tobytes())
        if i==107:im.save(OUT/'RBK01.png')
    proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':main()

