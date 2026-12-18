from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/local-evidence-intervention'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'LEI01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"LEI01 | Local evidence is not proof",30);tx(32,70,"Removing pixels at a predicted vehicle tests dependence, not whether it is a real car.",17,'#9fcbbe')
    d.rounded_rectangle((49,190,382,337),radius=17,outline='#46636a',width=2);x=91 if (i//50)%2==0 else 246;d.rounded_rectangle((84,228,178,284),radius=11,fill='#a4d2ba');d.rounded_rectangle((235,228,329,284),radius=11,outline='#d2ae70',width=3);d.rectangle((x-10,216,x+91,295),outline='#f0d195',width=4);tx(65,367,'Same edit shape. Different source pixels.',15)
    for j,(label,value) in enumerate([["True detections kept","265 / 271"],["False detections kept","33 / 33"],["Precision | local test","88.93%"],["Precision | confidence","89.26%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Both genuine and false detections depended on the pixels at their original location.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'LEI01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

