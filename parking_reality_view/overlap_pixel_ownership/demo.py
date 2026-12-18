from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/overlap-pixel-ownership'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'OPO01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"OPO01 | Whose pixel is it?",30);tx(32,70,"A box intersection is not an occlusion order. Some pixels belong to neither car.",17,'#9fcbbe')
    tx(33,118,'Schematic image coordinates',19)
    shift=int(10*math.sin(i*math.pi/100));d.rectangle([58,171,252,326],outline='#87b9d3',width=3);d.rounded_rectangle([84,214,235,299],radius=29,fill='#41778c');d.rectangle([146+shift,219,346+shift,360],outline='#f0bf76',width=3);d.rounded_rectangle([172+shift,239,324+shift,322],radius=24,fill='#af783f')
    for px,py,color in [(154,233,'#83bdd6'),(204,273,'#f6c179'),(153,314,'#edf6ef')]:d.ellipse((px-5,py-5,px+5,py+5),fill=color,outline='#152d38')
    tx(36,387,'Blue / amber / neither',17,'#a9c4c8')
    for j,(label,value) in enumerate([["Normalized box center","80.52%"],["Lower box bottom","53.62%"],["Learned shape prior","77.61%"],["Mask + shape fallback","97.17%"],["Wrong owner if neither (M)","34.90%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"First four: jointly detected pairs, uniquely owned samples. Last: separate no-owner denominator.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'OPO01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

