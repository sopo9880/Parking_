from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/fragment-velocity-fit'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'FVF01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"FVF01 | More observations, clearer velocity?",30);tx(32,70,"Six points outside a four-second gap replace two; persistent offset and white noise differ.",17,'#9fcbbe')
    tx(36,130,'Two points vs six readings',17);d.line([52,318,352,237],fill='#68868b',width=3)
    for k in range(6):
        xx=60+k*51;yy=317-k*13+9*math.sin(i*.08+k);d.ellipse([xx-5,yy-5,xx+5,yy+5],fill='#97dfcc')
    d.line([60,304,316,238],fill='#ecc085',width=4);tx(53,375,'Synthetic observations and fit',15)
    for j,(label,value) in enumerate([["Scored starts","7,095"],["White noise: B to F","1,785 to 1,914"],["Clean: B to F","3,258 to 3,101"],["Persistent: B to F","2,350 to 2,251"],["Passed criteria","1 / 6"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"The extra readings help under independent noise but not under stable fragment bias.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'FVF01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

