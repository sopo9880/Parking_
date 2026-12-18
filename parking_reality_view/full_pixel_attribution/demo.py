from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/full-pixel-attribution'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'FPA01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"FPA01 | From overlaps to full frames",30);tx(32,70,"Each screen sample is counted once, including regions with no detected box.",17,'#9fcbbe')
    tx(32,130,'Full-field evidence',23)
    d.rectangle([43,184,358,350],outline='#79949e',width=2)
    for cx,cy,fill in [(100,238,'#699b9c'),(193,257,'#82b2ae'),(235,264,'#c99865')]:d.rounded_rectangle([cx-38,cy-21,cx+38,cy+21],radius=13,fill=fill)
    px=48+int((i%100)/99*298);d.line((px,185,px,348),fill='#c5d8cf',width=2);tx(42,376,'Many regions have 0 or 1 candidate.',17,'#b7d3c6')
    for j,(label,value) in enumerate([["Single mask, owner recall","87.22%"],["Multiway vote, recall","87.24%"],["Gain over all unique pixels","+0.021 pp"],["No matched detector","116,676"],["Three-or-more, correct","7,612 to 7,540"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Full-image ownership: modest fewer unmarked claims, not a new vehicle detector.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'FPA01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

