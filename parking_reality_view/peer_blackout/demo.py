from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/peer-blackout'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'PBO01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"PBO01 | When one view stops updating",30);tx(32,70,"One view is 30 minutes old; the neighbours are no more than 5 minutes old.",17,'#9fcbbe')
    tx(35,125,'Synthetic observation timeline',19)
    d.line((53,252,360,252),fill='#94b8af',width=3)
    for x in [70,350]:d.ellipse((x-7,245,x+7,259),fill='#9edbbe')
    tx(38,273,'target last seen',17);tx(308,275,'now',17)
    xx=322+int(16*math.cos(i*.04));d.ellipse((xx-6,214,xx+6,226),fill='#e7b979')
    tx(35,345,'Fresh detection' if i<100 else 'No box: uncertain absence',19)
    for j,(label,value) in enumerate([["Scored place-times","46,718"],["Stale-only errors","5,374"],["Peer-update errors","4,716"],["Positive fixes / harms","990 / 41"],["Negative fixes / harms","253 / 544"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"A missing box is weaker evidence than a fresh detection.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'PBO01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

