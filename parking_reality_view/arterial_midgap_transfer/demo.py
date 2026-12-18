from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/arterial-midgap-transfer'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'NXT01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"NXT01 | Do parking results travel?",30);tx(32,70,"A frozen parking rule faces one urban boulevard and two freeways; no site-specific tuning.",17,'#9fcbbe')
    tx(32,128,'Road transfer, schematic',17);d.rectangle([52,192,363,366],fill='#29414c');d.line([52,243,363,243],fill='#d3cbab',width=2);d.line([52,313,363,313],fill='#d3cbab',width=2)
    for k in range(4):
        px=60+(i*(1+k*.15)+k*53)%272;py=[210,263,322,283][k];d.rounded_rectangle([px,py,px+25,py+12],3,fill=['#8ed8ca','#edbb84','#aae0c2','#ebca98'][k])
    tx(50,387,'No original road imagery',15)
    for j,(label,value) in enumerate([["Public road starts","6,972"],["Clean: joint hits","3,173"],["Noise + dropout: hits","1,695"],["Noisy correct-ID control","1,856"],["Noisy false links","433"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"The boulevard had 94 false links out of 729 accepted clean links; site transfer is not guaranteed.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'NXT01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

