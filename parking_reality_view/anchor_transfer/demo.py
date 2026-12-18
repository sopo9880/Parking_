from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/anchor-transfer'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'GAT01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"GAT01 | Linking previously unseen positions",30);tx(32,70,"A location on the ground is not a vehicle identity.",17,'#9fcbbe')
    tx(35,122,'Local support triangle',19)
    pts=[(65,365),(315,355),(190,183)];d.polygon(pts,fill='#244857',outline='#79bba7',width=3)
    for a,b in pts:d.ellipse((a-6,b-6,a+6,b+6),fill='#a8d6c8')
    k=min(1,max(0,(i%100-12)/68));xx=int(128+214*k);yy=300;inside=xx<=263
    d.ellipse((xx-8,yy-8,xx+8,yy+8),fill='#9cddb6' if inside else '#efac72')
    tx(35,393,'Inside: propose' if inside else 'Outside: abstain',19)
    for j,(label,value) in enumerate([["Eligible new links","67"],["Affine: same / wrong","43 / 2"],["Affine: unverified","21"],["Local: same / wrong","13 / 0"],["Local: unverified","0"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"A triangle gives a conservative proposal only inside its anchor support.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'GAT01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

