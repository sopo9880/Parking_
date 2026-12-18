from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/window-distinct-bounds'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'WDB01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"WDB01 | Counting distinct observations",30);tx(32,70,"A count can fall inside a range even if the true vehicle assignments are impossible.",17,'#9fcbbe')
    tx(35,132,'Synthetic observation fragments',17)
    for j,(x,e) in enumerate([(60,160),(78,166),(183,237),(244,331),(190,280)]):
        yy=193+j*34;d.rounded_rectangle([x,yy,e,yy+11],5,fill=['#7dc9b9','#e9c383','#7dc9b9','#7dc9b9','#e9c383'][j])
    xx=57+(i%148)*2;d.line([xx,180,xx,350],fill='#668692',width=2);tx(43,381,'Different chains can give the same count',15)
    for j,(label,value) in enumerate([["60-second windows","16"],["Truth count in interval","16 / 16"],["Mean width, B to P","69.06 to 47.25"],["True cover permitted","1 / 16"],["True links removed","119 / 152"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Counts refer to vehicles observed during a window, not current parking occupancy.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'WDB01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

