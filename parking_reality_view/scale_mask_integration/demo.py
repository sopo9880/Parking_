from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/scale-mask-integration'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'SPI01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"SPI01 | Where should duplicate suppression run?",30);tx(32,70,"Same model budget: three standard views and one selected premium view.",17,'#9fcbbe')
    names=['low 960','premium 1344','low 960'];mode=['S: raw in all views','J: filter all three','X: keep premium raw'][(i//65)%3];tx(32,116,mode,23)
    for j,name in enumerate(names):
        y=174+j*78;d.rounded_rectangle((32,y,402,y+63),7,outline='#88b9cf',width=2);tx(46,y+20,name,17);d.rectangle((224,y+11,268,y+41),outline='#f6d28d',width=3);d.rectangle((302,y+13,344,y+43),outline='#f6d28d',width=3)
        if i<65 or (i>=130 and j==1):d.rectangle((232,y+16,272,y+46),outline='#ed8b87',width=2)
    for j,(label,value) in enumerate([["Field count error: S / J / X","321 / 337 / 276"],["All 3 counts right (out of 94)","2 / 0 / 4"],["Occupied points (out of 45)","36 / 36 / 36"],["Public F1 at .50 (%)","39.35 / 39.49 / 39.45"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"The premium view helped more when its unfiltered detections were retained.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Right side: field-development aggregates and public photos, not source CCTV.',15,'#b4c6c9')
    if i==122:im.save(O/'SPI01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

