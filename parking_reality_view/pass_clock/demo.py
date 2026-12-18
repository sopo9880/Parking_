from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/pass-clock'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'PTC01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"PTC01 | Clock error or a longer crossing?",30);tx(32,70,"An observed delay includes both physical travel and the difference between the two clocks.",17,'#9fcbbe')
    d.rectangle((34,142,404,380),outline='#64838e',width=2);tx(50,156,'A to B',17);tx(50,270,'B to A',17)
    a=64+int(256*(i%100)/99);b=350-int(256*(i%100)/99);d.line((60,225,367,225),fill='#668a9c',width=3);d.line((60,335,367,335),fill='#668a9c',width=3);d.ellipse((a-7,218,a+7,232),fill='#f1bd79');d.ellipse((b-7,328,b+7,342),fill='#8aceb3')
    for j,(label,value) in enumerate([["Eligible calibrations","10 / 24"],["Median error | answered","0.20 s"],["No correction | recall","53.02%"],["Calibrate or abstain","79.74%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"4 m virtual gap, persistent +/- 2 s offsets. The same 12 clips are evaluated twice.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'PTC01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

