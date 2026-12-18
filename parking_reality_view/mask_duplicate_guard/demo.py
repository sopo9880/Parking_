from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/mask-duplicate-guard'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'MDG01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"MDG01 | When do two outlines mean one car?",30);tx(32,70,"Mask overlap can remove a duplicate without repairing an unseen car elsewhere.",17,'#9fcbbe')
    d.rounded_rectangle((76,210,285,313),radius=20,fill='#7eadb1');d.rectangle((66,199,298,326),outline='#c9dfba',width=3);x=85+int(5*math.sin(i/20));d.rectangle((x,215,x+200,315),outline='#dbb77a' if i%100<70 else '#637677',width=3);tx(46,368,'One retained outline, one competing outline',15)
    for j,(label,value) in enumerate([["Unmatched detections","188 to 96"],["Matches at IoU 0.50","4098 to 4097"],["Matches at IoU 0.75","3940 to 3934"],["Count error sum","1782 to 1797"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Fewer unmatched boxes did not mean a more accurate count.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'MDG01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

