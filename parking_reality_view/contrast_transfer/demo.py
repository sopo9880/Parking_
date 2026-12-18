from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/contrast-transfer'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'CTR01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"CTR01 | Can contrast gains travel?",30);tx(32,70,"Public parking-camera transfer test; no photos or per-car material included.",17,'#9fcbbe')
    tx(35,124,'Same input, different light mapping',17)
    for n,(lab,boost) in enumerate([('raw',False),('contrast',True)]):
        y=185+85*n;tx(35,y,lab,17)
        for k in range(12):
            v=int(41+8*k+10*math.sin(i*.052+k*.2));v=max(0,min(255,(v-82)*2+110 if boost else v));d.rectangle((131+21*k,y,151+21*k,y+40),fill=(v,v,v))
    tx(35,365,'Improvement in one camera did not transfer.',15)
    for j,(label,value) in enumerate([["Public cars / photos","12,591 / 192"],["F1 delta, PUCPR","-1.03 pp"],["F1 delta, UFPR04","+0.12 pp"],["Recovered vs lost","175 vs 228"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Matched locations, not image brightness alone, decide whether to replace the baseline.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'CTR01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

