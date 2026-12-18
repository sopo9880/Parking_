from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/open-view-enrollment'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'OVE01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"OVE01 | Rejecting is not recognizing",30);tx(32,70,"Known camera views versus withheld cameras from the same parking site.",17,'#9fcbbe')
    for j in range(3):
        x=48+j*112;d.rectangle((x,163,x+90,220),outline='#9fbab2',width=2);tx(x+13,183,'Slot '+str(j+1),15)
    col='#e4bc87';tx(54,276,'Query: accept or hold?',19,col);tx(54,339,'Unknown is not a valid assignment.',15)
    for j,(label,value) in enumerate([["Public: known correct","0 / 54"],["Public: unknown rejected","54 / 54"],["Archive: known correct","50 / 54"],["Archive: unknown rejected","27 / 27"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Positive-only calibration rejected every public query, including all valid ones.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements use a public benchmark and archived panels; all drawings are synthetic.',15,'#b4c6c9')
    if i==122:im.save(O/'OVE01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

