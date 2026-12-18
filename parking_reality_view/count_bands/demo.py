from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import json,subprocess
OUT=Path(__file__).resolve().parents[1]/'reports/count-bands'
def ft(n):
    for p in ['C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if Path(p).is_file():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    m=json.loads((OUT/'summary.json').read_bytes())['field'];f14,f18,f22,f32=[ft(n) for n in (14,18,22,32)]
    enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'CBI01.mp4')],stdin=subprocess.PIPE)
    for i in range(200):
        im=Image.new('RGB',(960,540),'#111f30');d=ImageDraw.Draw(im);d.text((38,25),'CBI01   |   An interval can cover a count and still be wide',font=f32,fill='white')
        d.text((40,91),'94 earlier field observations / anonymous aggregate; no camera footage',font=f18,fill='#b4d0ca')
        d.text((38,150),'Method',font=f18,fill='#ced7e0');d.text((171,150),'Mean interval width (vehicles)',font=f18,fill='#ced7e0');d.text((666,150),'All three panels covered',font=f18,fill='#ced7e0')
        for j,k in enumerate(('E','F','S','D','W')):
            y=203+47*j;v=m[k];d.text((50,y-6),k,font=f22,fill='white');n=int(350*v['width']/50*min(1,(i+1)/30));d.rectangle((170,y,170+n,y+17),fill='#79c7ba');d.text((546,y-5),f"{v['width']:.2f}",font=f18,fill='white');d.text((715,y-5),f"{100*v['joint']:.0f}%",font=f18,fill='#f2bf8f')
        d.text((38,465),'At width 24 the interval includes 25 possible integers. A hit is not an exact prediction.',font=f18,fill='white')
        d.text((38,501),'Intervals apply to each panel separately, not to unique vehicles across the facility.',font=f14,fill='#aac0cc')
        if i==120:im.save(OUT/'CBI01.png')
        enc.stdin.write(im.tobytes())
    enc.stdin.close();assert enc.wait()==0
if __name__=='__main__':main()

