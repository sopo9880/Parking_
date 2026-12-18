from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/local-mask-overlap'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'LMO01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"LMO01 | Compare only the overlapping patch",30);tx(32,70,"Exact foreground intersections from saved, lossless cropped mask packets.",17,'#9fcbbe')
    tx(32,118,'Two packet rectangles',23);d.rectangle((42,184,288,335),outline='#e4ba84',width=3);left=110+int(28*math.sin(i/31));d.rectangle((left,252,left+174,398),outline='#8ac6d9',width=3);x0=left+14;d.rounded_rectangle((81,224,250,310),12,fill='#957245');d.rounded_rectangle((x0,272,x0+132,356),12,fill='#4a8095');d.rectangle((x0,272,min(x0+132,250),310),outline='#b1edbb',width=4);tx(48,407,'Overlap in common coordinates',17)
    for j,(label,value) in enumerate([["Field triple p95: full","4.21 ms"],["Field triple p95: patches","0.51 ms"],["Public photo p95: patches","0.33 ms"],["Candidate pairs identical","294 / 294"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Only stored-mask CPU comparison was timed, not camera capture or GPU inference.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Timings at right use archived public and field packets; no original camera frame is shown.',15,'#b4c6c9')
    if i==122:im.save(O/'LMO01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

