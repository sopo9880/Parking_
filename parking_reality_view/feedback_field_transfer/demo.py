from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/feedback-field-transfer'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'PFT01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"PFT01 | When extra boxes mislead the scheduler",30);tx(32,70,"One premium read per triple; the policy is unchanged from the public study.",17,'#9fcbbe')
    tx(32,114,'Same policy, different site',23)
    for j,(label,num) in enumerate([('Public',.82),('Field',1.48)]):
        y=195+j*97;tx(40,y,label,19);d.rectangle((134,y+9,134+int(152*num),y+29),fill='#9bc7a8' if j==0 else '#e59a85');d.line((286,y+3,286,y+35),fill='white',width=2)
    tx(41,401,'Bar: error relative to size-based route',17)
    for j,(label,value) in enumerate([["Field count error: size / feedback","321 / 476"],["All three counts exactly right","2 / 0 of 94"],["Unchanged truth, counts changed","156 / 164"],["Positive points within 20 px","36 / 36 of 45"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"More new detections were not evidence that the per-view count got closer to the truth.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Bars are study aggregates; no original field images or individual records are shown.',15,'#b4c6c9')
    if i==122:im.save(O/'PFT01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

