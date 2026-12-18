from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
from rlm_stats import OUT
def ft(n):
    for p in ['C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if Path(p).is_file():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    m=json.loads((OUT/'summary.json').read_bytes())['methods'];f14,f18,f24,f31=[ft(n) for n in (14,18,24,31)]
    enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'RLM01.mp4')],stdin=subprocess.PIPE)
    for i in range(200):
        im=Image.new('RGB',(960,540),'#14242e');d=ImageDraw.Draw(im);d.text((34,24),'RLM01   |   Can a recent map repair old positions?',font=f31,fill='white')
        d.text((35,86),'Each group: center F1 at the later dates, measured on real public images',font=f18,fill='#bedacc')
        for j,g in enumerate(['cam3','cam5','cam7','cam9','ufpr04','pucpr']):
            x=43+j*148;d.text((x,165),g.upper(),font=f18,fill='white')
            for k,col,offset in [('O','#90c7b7',0),('R','#e5ab70',31),('AO','#ae9cd0',62)]:
                v=m[k]['by_camera'][g];h=int(155*v*min(1,(i+1)/38));d.rectangle((x+offset,367-h,x+offset+22,367),fill=col)
        d.line((34,369,919,369),fill='#8c9e9d',width=2)
        d.text((36,405),'Green: old automatic map     Amber: recent automatic map     Violet: old reference annotations',font=f18,fill='white')
        d.text((36,453),'Reference annotation transfer is diagnostic only. It never controls the automatic maps.',font=f14,fill='#d0dbe2')
        d.text((36,491),'Aggregate visualization / no original footage or camera coordinates shown',font=f14,fill='#b0bfc9')
        if i==120:im.save(OUT/'RLM01.png')
        enc.stdin.write(im.tobytes())
    enc.stdin.close();assert enc.wait()==0
if __name__=='__main__':main()

