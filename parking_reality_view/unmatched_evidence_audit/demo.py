from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/unmatched-evidence-audit'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'UEA01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"UEA01 | What kind of error was it?",30);tx(32,70,"Boxes that fail one-to-one matching are not all inventions by the model.",17,'#9fcbbe')
    d.rounded_rectangle((74,213,272,315),radius=14,fill='#7198a0');d.rectangle((62,201,279,327),outline='#b0dbc4',width=3);x=87+int(9*math.sin(i/23));d.rectangle((x,224,x+179,335),outline='#e5b679',width=3);tx(44,367,'Two predictions. One available label.',17)
    for j,(label,value) in enumerate([["Competes with matched car","112 / 238"],["Could fit an unmatched car","10 / 238"],["Other center support","10 / 238"],["No center support","106 / 238"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Confidence found more competing boxes, not more detections without center support.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'UEA01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

