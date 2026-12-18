from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,subprocess
from fstats import OUT
def ft(n):
    for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    s=json.loads((OUT/'summary.json').read_bytes())['methods'];pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','850x440','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'FRZ01.mp4')],stdin=subprocess.PIPE)
    F,S,T=ft(24),ft(18),ft(15)
    for i in range(240):
        im=Image.new('RGB',(850,440),'#14222e');d=ImageDraw.Draw(im);d.text((24,17),'FRZ01   |   A newly delivered picture may not be a new observation',font=F,fill='white')
        tick=i//10%12;d.text((25,74),'Synthetic source history: every square is one delivery.',font=S,fill='#c5d4d9')
        for k in range(12):
            x=25+67*k;f=3 if 4<=k<=8 else k;d.rounded_rectangle((x,126,x+59,183),5,fill='#866b41' if 4<=k<=8 else '#335859',outline='white' if tick==k else '#6b7a79',width=3 if tick==k else 1);d.text((x+19,141),str(f),font=S,fill='white')
        d.text((26,208),'Numbers denote source samples. Repeated samples do not imply a vehicle appeared or left.',font=T,fill='#ced8df')
        d.text((26,254),'Held-out detection of recompressed repeats (after one-sample grace)',font=S,fill='white')
        for j,(m,lab,col) in enumerate((('B','Exact pixels','#c0b0a6'),('D','Mean change','#7aa7bd'),('R','Block-change score','#80c8a2'))):
            y=297+j*30;d.text((27,y),lab,font=T,fill='#d2dfe6');v=s[m]['J'];d.rectangle((212,y+4,213+486*v,y+16),fill=col);d.text((722,y),f'{v:.1%}',font=T,fill='white')
        d.text((25,401),'Identical pixels cannot prove freshness. These are simulated faults, not on-site incidents.',font=T,fill='#ddc9a3')
        pr.stdin.write(im.tobytes())
        if i==67:im.save(OUT/'FRZ01.png')
    pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()
