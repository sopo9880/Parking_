from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/motion-onset-budget'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'MOB01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"MOB01 | Which view gets the next read?",30);tx(32,70,"Three simultaneous thumbnails; one detailed read every 0.4 seconds.",17,'#9fcbbe')
    sel=[0,1,2,1,0,2,1,0,2,0][(i//15)%10];tx(32,116,'Illustrated schedule',23)
    for j in range(3):
        y=170+78*j;d.rounded_rectangle((32,y,396,y+61),7,outline='#9fe3b1' if j==sel else '#617d8b',width=4 if j==sel else 2);tx(46,y+15,'View '+str(j+1),17);x=166+int(95*abs(math.sin(i/31+j)));d.rounded_rectangle((x,y+17,x+44,y+42),5,fill='#e6ae78');tx(305,y+17,'READ' if j==sel else 'skip',15)
    for j,(label,value) in enumerate([["Early opportunity: cycle","50.00%"],["Current motion","51.16%"],["Rising motion","50.79%"],["Mean wait: cycle / rising","0.50 / 0.55 s"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"An early opportunity is a scheduled view, not a correctly detected departure.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'MOB01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

