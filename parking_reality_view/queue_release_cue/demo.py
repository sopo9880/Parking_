from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/queue-release-cue'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'QLE01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"QLE01 | Does a moving leader predict release?",30);tx(32,70,"A stopped vehicle is not necessarily waiting for the nearest car ahead.",17,'#9fcbbe')
    x=255+int(35*min(i/90,1));d.line((54,272,390,272),fill='#4e6c72',width=3);d.rounded_rectangle((83,235,169,288),radius=9,fill='#a2d1b6');d.rounded_rectangle((x,235,x+72,288),radius=9,fill='#c1a079');tx(52,357,'Observe the leader; score the follower later.',15)
    for j,(label,value) in enumerate([["Front cue present","11 / 709"],["Forward gain after cue","4 / 11"],["Brier | own motion","0.07473"],["Brier | own + front","0.07528"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Pure trajectory observations with known tracks; not a control or driver-intent model.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'QLE01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

