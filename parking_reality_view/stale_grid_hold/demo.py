import json,math,subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from hstats import OUT
def ft(n):
    for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    s=json.loads((OUT/'summary.json').read_bytes());pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','850x450','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'SGH01.mp4')],stdin=subprocess.PIPE)
    F,S,T=ft(24),ft(18),ft(15)
    for i in range(240):
        im=Image.new('RGB',(850,450),'#102431');d=ImageDraw.Draw(im);d.text((24,18),'SGH01   |   When the picture stops, which cells should say unknown?',font=F,fill='white')
        d.text((25,70),'Invented diagram: orange is withheld, not empty.',font=S,fill='#d3dfe1')
        for y in range(8):
            for x in range(10):
                a=25+x*32;b=132+y*25;dyn=(x-(i//30)%7)**2+(y-4)**2<8
                d.rectangle((a,b,a+29,b+22),fill='#a7834f' if dyn else '#294653')
        d.text((377,116),'Preventable stale errors hidden in public test replay',font=S,fill='white')
        for j,(k,t,col) in enumerate((('U','Uniform','#aeb8bb'),('D','Count changes','#7fb2cd'),('F','Optical flow','#82c49f'),('Z','Whole frame','#c4ad82'))):
            y=171+38*j;v=s['prevention'][k];d.text((380,y),t,font=T,fill='#cddcde');d.rectangle((506,y+3,507+207*v,y+17),fill=col);d.text((735,y),f'{v:.1%}',font=T,fill='white')
        d.text((25,365),'Uniform, count changes and flow withhold the same 36 of 144 cells when alerted.',font=S,fill='#ebd8b5')
        d.text((25,411),'Real public camera samples; simulated interruptions. A hidden cell is not a correct report.',font=T,fill='#bdcdd3')
        pr.stdin.write(im.tobytes())
        if i==82:im.save(OUT/'SGH01.png')
    pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()
