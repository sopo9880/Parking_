"""Invented queues and measured on-time slots. No original CCTV, timestamps or object positions."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,subprocess
from qstats import OUT
def ft(n):
    for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    s=json.loads((OUT/'summary.json').read_bytes())['rates'];pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','850x460','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'AMQ01.mp4')],stdin=subprocess.PIPE)
    F,S,T=ft(24),ft(18),ft(15)
    for i in range(240):
        im=Image.new('RGB',(850,460),'#112431');d=ImageDraw.Draw(im);d.text((24,16),'AMQ01   |   A full queue is not a fresh three-camera view',font=F,fill='white')
        d.text((25,70),'Illustration: frames are queued while a single GPU runs.',font=S,fill='#bad7da')
        for c in range(3):
            y=137+50*c;d.text((28,y),f'CAM {c+1}',font=T,fill='white')
            for j in range(2+(i//22+c*3)%6):
                x=101+27*j;d.rounded_rectangle((x,y,x+20,y+18),radius=3,fill=('#69afae','#86b4cf','#d0ad78')[c])
        d.text((359,131),'Measured usable three-view reports',font=S,fill='white')
        for j,k in enumerate('FNQA'):
            x=368;y=177+j*32;d.text((x,y),k,font=T,fill='#cdd9df');v=s['35'][k]['available'];d.rectangle((398,y+4,399+253*v,y+17),fill='#7dbeae');d.text((674,y),f'{v:.1%} at 35 Hz',font=T,fill='white')
        d.text((25,332),'F: FIFO    N: latest arrival    Q: latest source    A: latest source + oldest view priority',font=T,fill='#edd0a3')
        d.text((25,385),'Measured on one computer. Public camera photos; controlled input rate and delivery jitter.',font=T,fill='#c3d3d5')
        pr.stdin.write(im.tobytes())
        if i==85:im.save(OUT/'AMQ01.png')
    pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()
