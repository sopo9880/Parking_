from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
from stats import OUT
from warp import *
def ft(sz):
    for s in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(s).is_file():return ImageFont.truetype(s,sz)
    return ImageFont.load_default()
def main():
    res=json.loads((OUT/'summary.json').read_bytes())['modes'];w,h=960,540
    pts=np.array([(x,y) for y in (90,220) for x in (100,200,300,400,500)],float)
    enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'RGM01.mp4')],stdin=subprocess.PIPE)
    f14,f18,f23,f30=[ft(s) for s in (14,18,23,30)]
    for j in range(200):
        im=Image.new('RGB',(w,h),'#101c2b');d=ImageDraw.Draw(im);d.text((34,23),'RGM01   |   Does an old map fit the new view?',font=f30,fill='#f5f1e9')
        d.text((35,82),'Synthetic camera shift / not footage',font=f18,fill='#9fdacc');d.text((520,82),'Six public camera layouts / measured',font=f18,fill='#9fdacc')
        m=planted(0);frac=min(1,j/65);m=E*(1-frac)+m*frac
        for i,(b,e) in enumerate(zip(pts,apply(m,pts))):
            x,y=b*.66+[30,150];u,v=e*.66+[30,150];d.rectangle((u-18,v-30,u+18,v+30),outline='#d2c6aa',width=2)
            d.ellipse((x-4,y-4,x+4,y+4),fill='#f29e69');d.ellipse((u-3,v-3,u+3,v+3),fill='#70d8b9')
        d.text((36,365),'Orange: old position     Mint: transferred position',font=f14,fill='#cedbdd')
        for i,k in enumerate(['I','D','G','W','WF']):
            y=135+i*51;v=res['raw'][k]['macro_f1'];d.text((520,y),k,font=f18,fill='white');d.rectangle((570,y+4,800,y+19),fill='#22364b')
            d.rectangle((570,y+4,570+int(230*v),y+19),fill='#75ceb7');d.text((814,y-3),f'{100*v:.1f}%',font=f18,fill='white')
        d.text((520,407),'Mean center F1 on original frames',font=f14,fill='#cedbdd')
        d.text((36,454),'I fixed    D direct    G distributed    W two routes agree    WF fallback to fixed',font=f18,fill='white')
        d.text((36,497),'A picture can align in one corner and still be wrong elsewhere.',font=f14,fill='#bac9d2')
        if j==120:im.save(OUT/'RGM01.png')
        enc.stdin.write(im.tobytes())
    enc.stdin.close();assert enc.wait()==0
if __name__=='__main__':main()

