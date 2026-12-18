from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/midgap-route-bridge'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'MRB01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"MRB01 | The middle of a missing path",30);tx(32,70,"Four observed positions frame a 4 s gap. The midpoint is only revealed for scoring.",17,'#9fcbbe')
    tx(34,122,'Illustrative path, not a track',17);d.line([(52,326),(327,273)],fill='#719396',width=2)
    path=[(52+k*2.75,326-k*.53-70*math.sin(k*math.pi/100))for k in range(101)];d.line(path,fill='#38aaae',width=4);j=int((i%100));cx,cy=path[j];d.ellipse([cx-5,cy-5,cx+5,cy+5],fill='#ffce77');d.ellipse([184,293,194,303],outline='#e8a76b',width=2);tx(157,320,'straight',15);tx(147,197,'bent path',15);tx(42,373,'t = 0 s',17);tx(292,373,'t = 4 s',17)
    for j,(label,value) in enumerate([["Moving cases","2,553"],["Straight midpoint MAE","0.711 m"],["Velocity midpoint MAE","0.219 m"],["Local analog MAE","0.218 m"],["Local analog support","617 / 2,553"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Shown after reappearance, not in real time. The vehicle match is assumed correct.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'MRB01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

