from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/guarded-footprint-rescue'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'GFR01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"GFR01 | Does a second detector help?",30);tx(32,70,"48 public parking photos, one per date and site; 144 fresh native inference passes.",17,'#9fcbbe')
    tx(32,129,'Detector proposals',23)
    for idx in range(17):
        x=45+(idx%5)*62;y=202+(idx//5)*33;col='#79a5a0' if idx<8 else '#b5895a';d.rounded_rectangle([x,y,x+48,y+21],radius=4,fill=col)
    x=45+(i//16%5)*62;d.rectangle([x-4,229,x+53,261],outline='#e2d392',width=2);tx(35,387,'Synthetic layout; no source imagery.',17,'#b9d7cc')
    for j,(label,value) in enumerate([["Base mask matches","700 / 3,183"],["Unvetted additions","350 / 364"],["Witnessed additions","194 / 197"],["Equal scored quota","184 vs 179 / 187"],["Small misses recovered","16 / 665"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"High precision on selected additions does not mean most missing vehicles were found.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'GFR01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

