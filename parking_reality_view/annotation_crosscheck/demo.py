from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess,math
O=Path(__file__).resolve().parent.parent/'reports/annotation-crosscheck';tag="OXC01"
def main():
    p=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());heading=ImageFont.truetype(str(p),29);body=ImageFont.truetype(str(p),21);small=ImageFont.truetype(str(p),16)
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','960x540','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/(tag+'.mp4'))],stdin=subprocess.PIPE)
    for t in range(200):
        im=Image.new('RGB',(960,540),'#12242d');d=ImageDraw.Draw(im);d.text((30,26),"OXC01 | Two annotations, the same photograph",font=heading,fill='white')
        for y in range(4):
            for x in range(4):
                a,b=50+80*x,166+44*y;d.rectangle((a,b,a+59,b+29),outline='#89a69e',width=2)
                if (y*3+x)%4==1:d.ellipse((a+23,b+7,a+37,b+21),fill='#8bceae')
                elif (y*3+x)%5==2:d.ellipse((a+23+int(20*math.sin(t/100)),b+5,a+37+int(20*math.sin(t/100)),b+19),fill='#e9b889')
        d.text((45,368),'Synthetic positions, not original locations',font=small,fill='#bbc8c2')
        for i,line in enumerate(["46 byte-identical image pairs","2,872 original locations matched","2,477 known states agreed","395 original states unspecified","0 / 495 recovered in original XML"]):d.text((429,135+57*i),line,font=body,fill='#b1dfc7')
        d.text((30,475),"Real measurements use public PKLot and MetaPKLot. No original images, coordinates or XML shown.",font=small,fill='#e5c7a1')
        if t==120:im.save(O/(tag+'.png'))
        proc.stdin.write(im.tobytes())
    proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':main()
