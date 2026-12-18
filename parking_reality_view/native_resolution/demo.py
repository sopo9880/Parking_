"""Only invented shapes. No source photos, coordinates, camera names or weights in the demo."""
from pathlib import Path
import numpy as np,cv2,subprocess
from PIL import Image,ImageDraw,ImageFont
OUT=Path(__file__).resolve().parents[1]/'reports'/'native-resolution'
def font(n):
    for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','830x450','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'NR01.mp4')],stdin=subprocess.PIPE)
    base=Image.new('RGB',(92,55),'#193743');d=ImageDraw.Draw(base)
    for j in range(3):
        for k in range(9):
            x=k*10+3;y=j*16+5;d.line((x-1,y-2,x-1,y+7),fill='#8a8c79');d.rounded_rectangle((x+1,y,x+6,y+7),radius=1,fill=('#43bea6' if (j+k)%3 else '#efae51'));d.rectangle((x+2,y+2,x+5,y+3),fill='#233749');d.point((x+1,y+6),fill='ivory')
    a=np.array(base);b=cv2.resize(cv2.resize(a,(37,22),interpolation=cv2.INTER_AREA),(92,55),interpolation=cv2.INTER_LINEAR)
    for i in range(240):
        im=Image.new('RGB',(830,450),'#0a1c28');d=ImageDraw.Draw(im)
        d.text((22,14),'NR01   |   More source pixels, or just larger pixels?',font=font(24),fill='white')
        d.text((23,59),'Same crop, same output size. Only the source detail changes in this illustration.',font=font(17),fill='#a7c5ce')
        d.text((24,105),'Native illustration',font=font(19),fill='#58dac1');d.text((438,105),'Reduced, then enlarged',font=font(19),fill='#efb762')
        for l,v in ((24,a),(438,b)):
            im.paste(Image.fromarray(cv2.resize(v,(368,220),interpolation=cv2.INTER_NEAREST)),(l,141))
            idx=min(5,i//40);cy,cx=divmod(idx,3);x=l+cx*368//3;y=141+cy*110
            d.rectangle((x,y,l+(cx+1)*368//3-1,y+109),outline='#faf7e0',width=3)
        d.text((22,383),'White = current ownership core. An object at a seam can still be cut or detected twice.',font=font(17),fill='#d2d4b9')
        d.text((23,416),'Synthetic only. The animation illustrates input conditions, not detections or measured accuracy.',font=font(15),fill='#95b7c6')
        proc.stdin.write(im.tobytes())
        if i==115:im.save(OUT/'NR01.png')
    proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':main()

