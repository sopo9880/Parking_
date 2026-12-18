from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/arrival-portal-rank'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'APT01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"APT01 | A ninety-second candidate list",30);tx(32,70,"Anonymous camera entry and exit regions, compared with time alone and a labeled training reference.",17,'#9fcbbe')
    tx(38,132,'Schematic camera portals',17)
    for k in range(3):
        yy=197+61*k;d.rounded_rectangle([48,yy,163,yy+32],5,outline='#729597',width=2);d.rounded_rectangle([256,yy,365,yy+32],5,outline='#729597',width=2);tx(64,yy+4,'Exit '+str(k+1),15);tx(271,yy+4,'Gate '+str(k+1),15)
        for j in range(3):d.line([164,yy+15,255,212+61*j],fill='#e0b577'if (i//30+k)%3==j else'#42616b',width=2)
    tx(48,392,'No camera images or tracks',15)
    for j,(label,value) in enumerate([["Candidate pairs","49,876"],["With a true option","389 / 747"],["Time / portal: top 5","39 / 42"],["Labeled training: top 5","304"],["Portal first guesses right","4 / 747"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Only 4 exact first choices. This is not an automatic identity rule.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'APT01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

