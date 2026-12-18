from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/premium-feedback-route'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'PFR01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"PFR01 | Spend the next premium read",30);tx(32,70,"Learn only from the last premium reads that the policy itself selected.",17,'#9fcbbe')
    tx(32,117,'Illustrative feedback history',23)
    for j in range(3):
        y=177+j*70;d.rounded_rectangle((33,y,391,y+50),6,outline='#88b6bf',width=2);tx(45,y+12,'View '+str(j+1),17);w=55+int((j+1)*23+12*math.sin(i/27+j));d.rectangle((142,y+19,142+w,y+31),fill=['#7cc2b1','#c7ab7b','#b58dc2'][j]);tx(294,y+13,'selected' if (i//19)%3==j else 'past',15)
    for j,(label,value) in enumerate([["Count error: size / feedback","1128 / 924"],["Position F1 at .50","87.06 / 88.72%"],["All-3 exact: size / feedback","4 / 3 of 72"],["Regret recovered vs oracle","65.6%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Each policy gets one premium read. Oracle is a retrospective bound, not a controller.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'PFR01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

