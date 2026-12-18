from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/union-instance-recovery'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'UIR01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"UIR01 | Who owns the pixels?",30);tx(32,70,"The shared foreground is exact, but the two original vehicle masks need not be.",17,'#9fcbbe')
    x=135+int(22*math.sin(i/32));d.ellipse((55,172,225,268),fill='#8ed8c2');d.ellipse((x,215,x+175,313),fill='#e8b879');tx(59,344,'Two owners can share pixels',17);d.ellipse((101,211,109,219),fill='#244952');d.ellipse((x+113,250,x+121,258),fill='#654222')
    for j,(label,value) in enumerate([["Field masks","677"],["Point split: IoU >= .90","174"],["Box clip: IoU >= .90","214"],["Exact correction","677"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Ground truth here is the archived model output, not a physical vehicle annotation.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right refer to archived field masks; shapes at left are synthetic.',15,'#b4c6c9')
    if i==122:im.save(O/'UIR01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

