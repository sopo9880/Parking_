from pathlib import Path
import math,subprocess,json
from PIL import Image,ImageDraw,ImageFont
OUT=Path(__file__).resolve().parents[1]/'reports/flow-direction-prior'
def main():
 z=json.loads((OUT/'summary.json').read_bytes());base=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());ft={i:ImageFont.truetype(str(base),i) for i in (15,18,23,32)}
 enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'FDP01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#efeee6');d=ImageDraw.Draw(im)
    def text(x,y,msg,n=18,c='#253838'):d.text((x,y),msg,font=ft[n],fill=c)
    text(38,18,'FDP01   |   Does earlier traffic predict the next turn?',32);text(38,76,'2-second projections from noisy anonymous centers. Curves below are a schematic.')
    def pt(t,h):return (92+270*t,330-85*min(1,t)**2*h)
    for j in range(5):
        ps=[pt(t/25,(j-1)*.8) for t in range(26)];d.line(ps,fill='#b3c4b5',width=4)
    t=(i%100)/99;d.line([pt(a/25,0) for a in range(26)],fill='#aa633c',width=3);d.line([pt(a/25,1.2) for a in range(26)],fill='#226c76',width=3)
    yy=pt(t,1.2);d.ellipse((yy[0]-6,yy[1]-6,yy[0]+6,yy[1]+6),fill='#216b73');text(60,403,'Previous traces can support different exits.',15)
    text(460,151,'Mean endpoint error (image pixels)',23)
    vals=z['methods'];s=180/max(v['endpoint'] for v in vals.values())
    for j,(k,name) in enumerate([('C','Constant velocity'),('A','Acceleration'),('F','Earlier paths'),('M','Half blend')]):
        y=224+j*43;text(455,y-6,name);v=vals[k]['endpoint'];d.rectangle((637,y,638+round(v*s),y+12),fill='#a46a4a' if k=='C' else '#538e88');text(838,y-6,f'{v:.2f}')
    text(40,465,'Scores are averaged over 12 clips of the same parking lot, not 12 different facilities.');text(40,507,'No original video, private geometry, operational driving decisions or vehicle identifiers.',15)
    if i==77:im.save(OUT/'FDP01.png')
    enc.stdin.write(im.tobytes())
 enc.stdin.close();assert not enc.wait()
if __name__=='__main__':main()
