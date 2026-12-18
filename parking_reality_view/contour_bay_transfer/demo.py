from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/contour-bay-transfer'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'CBT01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"CBT01 | A body point is not a bay point",30);tx(32,70,"Official vehicle-to-bay links are used only for scoring, never for prediction.",17,'#9fcbbe')
    tx(35,124,'One bay; two candidate points',17)
    d.polygon([(79,169),(238,181),(331,299),(165,305)],outline='#b1c3c2',width=3);dx=int(16*math.sin(i*.035))
    d.polygon([(100+dx,211),(185+dx,196),(258+dx,242),(292+dx,307),(230+dx,328),(141+dx,277)],fill='#3d6771',outline='#b6d4c2')
    for x,y,c in [(196+dx,257,'#9bdfab'),(228+dx,317,'#f3b877')]:d.ellipse((x-7,y-7,x+7,y+7),fill=c)
    tx(35,369,'Green: box center. Orange: contour tip.',15)
    for j,(label,value) in enumerate([["Matched / eligible","2,135 / 6,888"],["Box center: own bay only","99.95%"],["Refined contour point","67.03%"],["True contour lower point","74.10%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Better silhouettes cannot fix choosing the wrong physical target.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'CBT01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

