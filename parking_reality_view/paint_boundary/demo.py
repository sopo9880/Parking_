"""Synthetic timeline with actual stripe-response routine; private and public photos never opened."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np,cv2,subprocess
from surface import maps,score
OUT=Path(__file__).resolve().parents[1]/'reports/paint-boundary'
def ft(n):
    for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def create(k):
    im=Image.new('RGB',(360,190),'#344651');d=ImageDraw.Draw(im);occ=np.zeros((190,360),np.uint8)
    for y in (24,100):
        for x in range(20,341,48):d.line((x,y,x-8,y+50),fill='#d9d3ad',width=3)
        for j,x in enumerate(range(29,327,48)):
            if (k*5+j*3+y)%9<5:
                d.rounded_rectangle((x-3,y+2,x+39,y+44),radius=5,fill='#5dbda2');d.rectangle((x+4,y+12,x+31,y+21),fill='#2a4957')
                cv2.rectangle(occ,(x-3,y+2),(x+39,y+44),1,-1)
    return np.asarray(im),occ
def main():
    fs=[create(k) for k in range(8)];maps_,_=maps([score(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)) for a,m in fs],[m for a,m in fs]);mk=maps_[2]
    col=np.zeros((*mk.shape,3),np.uint8);col[:]=[29,45,53];col[cv2.dilate(mk,np.ones((3,3),np.uint8)).astype(bool)]=[252,207,108]
    pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','830x450','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'PBL01.mp4')],stdin=subprocess.PIPE)
    F,S=ft(24),ft(16)
    for i in range(240):
        k=(i//30)%8;im=Image.new('RGB',(830,450),'#102230');d=ImageDraw.Draw(im)
        d.text((24,16),'PBL01   |   Is a persistent bright stripe a parking boundary?',font=F,fill='white')
        d.text((24,67),'Left: changing synthetic occupation. Right: top 1% unmasked stripe responses across eight views.',font=S,fill='#c5d4d6')
        im.paste(Image.fromarray(fs[k][0]),(25,150));im.paste(Image.fromarray(col),(442,150));d.text((25,111),f'Synthetic observation {k+1} / 8',font=S,fill='white');d.text((442,111),'Mask-aware evidence, not a bay polygon',font=S,fill='#efc46d')
        d.text((24,374),'The algorithm is run on this invented scene. A missing line is not evidence that parking is forbidden.',font=S,fill='#c5d2ad')
        pr.stdin.write(im.tobytes())
        if i==106:im.save(OUT/'PBL01.png')
    pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

