"""Synthetic texture only. No dataset image, crop, coordinate or template in this video."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess,math
P=Path(__file__).resolve().parent;O=P.parent/'reports/vacancy-appearance-proof'
def main():
    f=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.is_file());font=lambda s:ImageFont.truetype(str(f),s);a,b=font(29),font(21)
    out=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'VEP01.mp4')],stdin=subprocess.PIPE)
    for t in range(200):
        im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
        d.text((28,22),'VEP01 | Can pixels corroborate vacancy?',font=a,fill='white')
        d.text((28,76),'No car box is not proof of vacancy. Compare earlier dates in the same view.',font=b,fill='#afd0bd')
        for y in range(8):
            for x in range(12):
                v=int(75+23*math.sin(x*1.7+y*.5)+7*math.cos(t*.04+x));d.rectangle((43+x*23,169+y*19,64+x*23,186+y*19),fill=(v,v+12,v+15))
        d.text((40,355),'Synthetic 12 x 8 texture',font=b,fill='white')
        for n,line in enumerate(['797 scored empty proposals','276 accepted after visual check','199 truly vacant; 77 still occupied','72.10% precision; minimum 75%']):
            d.text((406,152+n*56),line,font=b,fill='#a8d9be')
        d.text((28,465),'Actual inputs: public CNR-EXT. Illustration contains no original images.',font=b,fill='#e8c7a5')
        if t==120:im.save(O/'VEP01.png')
        out.stdin.write(im.tobytes())
    out.stdin.close();assert out.wait()==0
if __name__=='__main__':main()
