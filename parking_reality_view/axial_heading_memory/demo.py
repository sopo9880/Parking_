from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/axial-heading-memory'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'AHM01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"AHM01 | Which end is the front?",30);tx(32,70,"An unsigned body axis looks identical after 180 degrees. Reversing breaks motion-as-front.",17,'#9fcbbe')
    x=228-int(100*i/199);y=245;d.rounded_rectangle((x-55,y-26,x+55,y+26),9,fill='#a4cdbd');d.polygon([(x+45,y),(x+23,y-13),(x+23,y+13)],fill='#244153');d.line((43,317,180,317),fill='#ffb98c',width=4);d.polygon([(43,317),(61,308),(61,326)],fill='#ffb98c');tx(44,342,'Direction of travel',17);tx(51,165,'Vehicle front points right',17)
    for j,(label,value) in enumerate([["Reverse samples","3,473"],["Latest travel: correct","16"],["First travel: correct","2,700"],["Memory: correct","383"],["First-reverse / I answered","0 / 9,515"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Illustration: the car faces right but moves left. Without an independent front cue, the sign can stay wrong.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'AHM01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

