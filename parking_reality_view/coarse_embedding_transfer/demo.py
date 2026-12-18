from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/coarse-embedding-transfer'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'CEV01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"CEV01 | Does a generic encoder help?",30);tx(32,70,"Same held-out vehicle crops, four frozen representations. Schematics at left are not dataset photos.",17,'#9fcbbe')
    tx(40,136,'Coarse input grids',17)
    for x,step,mono in [(43,13,False),(222,6,True)]:
        for u in range(9 if step==13 else 21):
            for v in range(6 if step==13 else 14):
                lum=(35+int(22*math.sin(u*.6+i*.035))+v*6)
                d.rectangle((x+u*step,224+v*step,x+(u+1)*step-1,224+(v+1)*step-1),fill=(lum,lum,lum)if mono else(lum+38,lum+60,lum+48))
    tx(42,342,'Appearance is a clue, not identity.',17)
    for j,(label,value) in enumerate([["Mean RGB: top five","149 / 1,116"],["Encoder 8 x 6","218 / 1,116"],["Gray 32 x 24","199 / 1,116"],["Colour 32 x 24","230 / 1,116"],["Correct first / all","128 / 1,713"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Top-five gains were concentrated in certain viewpoints. The highest rank alone is unsafe.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'CEV01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

