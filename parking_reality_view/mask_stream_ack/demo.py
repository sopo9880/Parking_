from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/mask-stream-ack'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'MAK01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"MAK01 | Safe mask updates",30);tx(32,70,"Acknowledge the last frame before using it as a compression reference.",17,'#9fcbbe')
    for j in range(8):
        x=45+j*44;v=(i//14)%8;col='#d78b72' if j in (3,4) else ('#9edbc5' if j<=v else '#445d67');d.rectangle((x,204,x+29,245),fill=col)
    tx(50,160,'Simulated mask packets',17);tx(50,278,'Missing packet: do not reuse stale pixels',15);tx(50,310,'Use the last acknowledged reference',15,'#a2d6c0')
    for j,(label,value) in enumerate([["Field: frames","372"],["Public: frames","1,420"],["Burst extra loss: D","430 public"],["Burst extra loss: A","0 public"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Vehicle-mask union only. No vehicle identity or count is transported.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Counts at right refer to archived masks and simulated packet loss, not live network performance.',15,'#b4c6c9')
    if i==122:im.save(O/'MAK01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

