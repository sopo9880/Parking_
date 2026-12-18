from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/crop-error-transfer'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'CET01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"CET01 | Which detections need review?",30);tx(32,70,"Train on one camera; rank a different camera without tuning on its labels.",17,'#9fcbbe')
    d.rounded_rectangle((44,184,386,327),radius=12,outline='#48696c');tx(66,199,'194 review slots',19);n=int(20*min(i/80,1));d.rectangle((64,245,64+n*14,264),fill='#a7d9ab');d.rectangle((64,283,64+min(n,14)*14,302),fill='#87a9bf');tx(49,372,'Green: crop + confidence   Blue: confidence',15)
    for j,(label,value) in enumerate([["Confidence: errors found","14 / 87"],["Appearance + score","20 / 87"],["Equal review budget","194 boxes"],["Macro error AP","5.42 to 9.70%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"This is a review queue for visible predictions, not an automatic deletion rule.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'CET01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

