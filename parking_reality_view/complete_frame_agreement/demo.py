from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/complete-frame-agreement'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'CFA01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"CFA01 | What if all three detectors agree?",30);tx(32,70,"Left: a schematic, not a real CCTV image. Right: nine held-out public camera groups.",17,'#9fcbbe')
    tx(35,122,'Three agreeing passes',19);show=i>=65
    for j,(x,y) in enumerate([(59,204),(198,259),(91,328)]):
        d.rounded_rectangle((x,y,x+64,y+35),5,fill='#739193')
        if j!=2:
            for a,c in enumerate(('#71d6b8','#ffbc76','#aabaff')):d.rectangle((x-a*2-2,y-a*2-2,x+66+a*2,y+37+a*2),outline=c,width=1)
        elif show:d.rectangle((x-5,y-5,x+70,y+40),outline='#ff827d',width=3);tx(x+78,y,'shared miss',17,'#ffb8a3')
    for j,(label,value) in enumerate([["Eligible labeled frames","1,330"],["Strict agreement","149"],["All cars & positions correct","88 / 149"],["Unmatched by all three","29 cars"],["Camera 9: complete frames","0 / 28"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"All three can miss the same car, or agree on an extra box. Unanimity is not certification.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'CFA01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

