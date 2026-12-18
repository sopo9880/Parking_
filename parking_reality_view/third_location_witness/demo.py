from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/third-location-witness'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'TWC01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"TWC01 | Can camera C confirm a place?",30);tx(32,70,"A missing witness is not evidence that the end points differ.",17,'#9fcbbe')
    tx(35,122,'Anonymous cameras',19)
    seq=[(75,320),(206,182),(348,320)]
    d.line((seq[0],seq[2]),fill='#82cbb4',width=4)
    for t in range(0,16,2):
        u=t/16;v=(t+1)/16;d.line((75+131*u,320-138*u,75+131*v,320-138*v),fill='#b2bbb7',width=2)
    for k,(x,y) in enumerate(seq):
        d.ellipse((x-20,y-20,x+20,y+20),fill='#244953',outline='#83bfac',width=2);tx(x-8,y-15,'ACB'[k],19)
    tx(35,383,'Direct link: available' if i<95 else 'Third-view confirmation: none',19)
    for j,(label,value) in enumerate([["Direct candidates","66"],["No witness leg","62"],["Only one leg","4"],["Two supporting legs","0"],["Criteria passed","0 / 6"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Primary: fixed third camera per pair. Alternate triples are sensitivity checks.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'TWC01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

