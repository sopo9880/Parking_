from pathlib import Path
import subprocess,json,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/edge-profile-shift'
def main():
 z=json.loads((O/'measurements.json').read_bytes())['by'];font=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());f={n:ImageFont.truetype(str(font),n) for n in [16,19,22,30]};proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'EPS01.mp4')],stdin=subprocess.PIPE)
 for j in range(200):
    im=Image.new('RGB',(960,540),'#1b2b45');d=ImageDraw.Draw(im)
    def txt(x,y,s,n=19,c='#f5f1e3'):d.text((x,y),s,font=f[n],fill=c)
    txt(34,23,'EPS01    |    Can two tiny edge summaries witness camera shift?',30);txt(35,77,'From a whole image to two one-dimensional signals. No original images shown.')
    txt(35,145,'Illustrative axis profile',22)
    for k,col in [(0,'#edd084'),(1,'#56ceba')]:
        pts=[]
        for x in range(34,436):
            u=x/17-(.8*(j%100)/99 if k else 0);y=315-19*math.sin(u)-42*math.exp(-((u-9)/1.2)**2)-31*math.exp(-((u-18)/1.7)**2);pts.append((x,y))
        d.line(pts,fill=col,width=3)
    st='CNR' if j<100 else 'NDIS';txt(487,147,st+' | 2 px shift accuracy',22);txt(487,192,'Whole frame shifted');txt(487,252,'Only car silhouettes shifted');txt(487,312,'Cars + whole frame shifted')
    for a,y in [('P',192),('F',252),('B',312)]:
        v=z[st][a]['G'];txt(830,y,f"{v['ok']}/{v['count']}",22,'#7ce2cb')
    txt(35,429,'Payload: 220 to 280 bytes of edge samples (protocol headers excluded).');txt(35,470,'A compact signature can follow cars instead of the background. Not validated for real deployment.',16,'#a5c8bc')
    if j==130:im.save(O/'EPS01.png')
    proc.stdin.write(im.tobytes())
 proc.stdin.close();assert not proc.wait()
if __name__=='__main__':main()

