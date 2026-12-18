"""Only invented layout for animation; numerical bars are the published aggregates."""
import json,subprocess,shutil,math
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
from result import OUT
def font(sz):
    for s in ['C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if Path(s).is_file():return ImageFont.truetype(s,sz)
    return ImageFont.load_default()
def main():
    m=json.loads((OUT/'summary.json').read_bytes())['methods'];W,H=960,540
    a=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','20','-i','-','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'BLH01.mp4')],stdin=subprocess.PIPE)
    f14,f18,f23,f31=[font(x) for x in [14,18,23,31]]
    colors={'S':'#82909e','H':'#5bcfc4','M':'#f5bb6c','MH':'#b496ff'}
    for i in range(200):
        im=Image.new('RGB',(W,H),'#0a1521');d=ImageDraw.Draw(im);d.text((38,22),'BLH01   |   Where are the parking bays?',font=f31,fill='white')
        d.text((39,75),'Invented scene / explanation only',font=f18,fill='#adc7d1')
        d.text((507,75),'Six held-out camera layouts / measured',font=f18,fill='#adc7d1')
        d.rounded_rectangle((37,116,465,385),radius=13,fill='#213445')
        for r in range(2):
            for c in range(5):
                x,y=62+c*77,142+r*119;d.rectangle((x,y,x+52,y+90),outline='#a9bbbf',width=2)
                if (r*7+c+i//46)%4:
                    d.rounded_rectangle((x+8,y+12,x+45,y+71),radius=8,fill='#427b88')
                    d.ellipse((x+24,y+37,x+32,y+45),fill=colors['H'])
                elif i>70:d.ellipse((x+21,y+41,x+32,y+52),outline=colors['M'],width=2)
        d.text((48,398),'Dots: car centers / rings: proposed empty bays',font=f14,fill='#c5d9dd')
        for j,k in enumerate(('S','H','M','MH')):
            y=130+j*60;v=m[k]['macro_f1'];d.text((506,y),k,font=f23,fill=colors[k]);d.rectangle((560,y+8,797,y+23),fill='#213445')
            n=round(236*v*min(1,(i+1)/48));d.rectangle((560,y+8,560+n,y+23),fill=colors[k])
            d.text((815,y),f'{100*v:.1f}%',font=f23,fill='white')
        d.text((506,385),'Mean center F1 (each camera has one vote)',font=f14,fill='#c5d9dd')
        d.text((40,449),'S: learned layout prior    H: vehicle centers    M: RGB head    MH: equal mix',font=f18,fill='white')
        d.text((40,490),'No field footage, private geometry, or model weights are shown.',font=f14,fill='#8da4b0')
        if i==110:im.save(OUT/'BLH01.png')
        a.stdin.write(im.tobytes())
    a.stdin.close();assert a.wait()==0
if __name__=='__main__':main()

