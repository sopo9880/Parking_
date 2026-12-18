from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/crop-track-crosswalk'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'CTX01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"CTX01 | Are the two ID columns interchangeable?",30);tx(32,70,"Different public label spaces. Camera, time and crop size offer checks, not automatic identity.",17,'#9fcbbe')
    tx(40,140,'Two separate tables',19);tx(50,196,'Crop labels',17);tx(215,196,'Track keys',17)
    for j in range(3):
        y=245+45*j;d.rounded_rectangle((52,y,123,y+25),5,outline='#a9d6bd',width=2);d.rounded_rectangle((230,y,301,y+25),5,outline='#adc2dd',width=2)
        d.line((125,y+9,224,245+45*(2-j)+10),fill='#f1bf8e' if i>j*35 else '#536772',width=2)
    tx(40,398,'Match other views. Test the held-out view.',15)
    for j,(label,value) in enumerate([["Query JPEG headers","1,171"],["Same number + geometry","0"],["Other-view strict answers","1,046"],["Held-out geometry matches","1,000"],["Strict target-key collisions","1"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"A plausible crosswalk can still contradict time or merge two labels. Keep uncertain mappings separate.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'CTX01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

