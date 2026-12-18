import json,subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from vgt_stats import OUT
def ft(n):
    for p in ['C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if Path(p).is_file():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    z=json.loads((OUT/'summary.json').read_bytes())['methods'];ff=[ft(i) for i in (14,18,24,32)];sm,med,lg,title=ff
    enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'VGT01.mp4')],stdin=subprocess.PIPE)
    for i in range(200):
        im=Image.new('RGB',(960,540),'#122232');d=ImageDraw.Draw(im);d.text((35,24),'VGT01   |   Check the space before calling it empty',font=title,fill='white')
        stage=min(2,i//59);dt=['Early dates: discover candidates','Middle dates: look for evidence','Late dates: assess vacancies']
        for j,t in enumerate(dt):
            x=35+309*j;d.rounded_rectangle((x,90,x+289,135),radius=8,fill='#2d675f' if j==stage else '#26394d');d.text((x+8,102),t,font=med,fill='white')
        d.text((38,170),'Measured outcomes among published vacancy marks',font=lg,fill='white')
        for n,k in enumerate(('B','T','V','U','Q')):
            y=222+n*44;t=z[k]['total'];tot=t['reports'];d.text((38,y-6),k,font=lg,fill='white');x=89
            for a,color in [('empty','#6ac9ae'),('occupied','#e2a665'),('phantom','#c786b6')]:
                width=(int(560*t[a]/tot) if tot else 0)
                if width:d.rectangle((x,y,x+width,y+18),fill=color)
                x+=width
            d.text((696,y-5),f"{t['empty']:,} / {tot:,} correct",font=med,fill='white')
        d.text((38,455),'Mint: true empty     Amber: occupied     Mauve: no matching annotated bay',font=med,fill='#dbe1eb')
        d.text((38,496),'Timeline is illustrative. Bars use only pooled public benchmark counts.',font=sm,fill='#a9bcc9')
        if i==145:im.save(OUT/'VGT01.png')
        enc.stdin.write(im.tobytes())
    enc.stdin.close();assert enc.wait()==0
if __name__=='__main__':main()

