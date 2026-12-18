from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/blind-handoff'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'DXH01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"DXH01 | Handoff across a blind zone",30);tx(32,70,"A public trajectory is observed in two simulated views. The middle is deliberately hidden.",17,'#9fcbbe')
    d.rectangle((35,145,404,380),outline='#6d93a1',width=2);d.rectangle((168,145,267,380),fill='#344958');tx(178,158,'BLIND',17);tx(59,329,'View A',17);tx(302,329,'View B',17)
    cx=62+int(309*i/199);cy=229+int(13*math.sin(i/55))
    if cx<168 or cx>267:d.rounded_rectangle((cx-17,cy-8,cx+17,cy+8),5,fill='#eabd7b')
    else:tx(178,235,'unknown',17,'#eabd7b')
    for j,(label,value) in enumerate([["Most recent exit","92.48%"],["Fixed travel time","96.90%"],["Exit motion + space","99.56%"],["Abstain if uncertain","98.65%"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Right: F1 for 226 annotated crossings of a 4 m virtual gap, not real CCTV re-identification.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'DXH01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

