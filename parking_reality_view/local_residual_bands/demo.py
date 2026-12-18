"""No image inputs or per-timestamp records: aggregate plots only."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess,json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/local-residual-bands'
def font(n):
    for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    j=json.loads((OUT/'summary.json').read_bytes());fonts={n:font(n) for n in (15,18,22,31)}
    enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','960x540','-framerate','20','-i','-','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'QRC01.mp4')],stdin=subprocess.PIPE)
    for i in range(200):
        im=Image.new('RGB',(960,540),'#f8f4ea');d=ImageDraw.Draw(im)
        def txt(x,y,t,n=18,c='#1b3039'):d.text((x,y),t,font=fonts[n],fill=c)
        txt(38,20,'QRC01   |   A narrower band does not mean a safer count',31);txt(40,75,'Five camera-balanced public calibration neighborhoods; anonymous aggregates only.',18)
        d.line((41,119,914,119),fill='#a7a89c',width=2)
        if i<100:
            txt(40,144,'Field: width versus simultaneous coverage',22);txt(43,186,'Rule',15);txt(181,186,'Average width (vehicles)',15);txt(684,186,'All three views',15)
            for kidx,k in enumerate(('D','P','L','N','K')):
                y=230+40*kidx;v=j['field'][k];txt(46,y-6,k,22);d.rectangle((178,y,179+int(v['width']*15*min(1,(i+1)/16)),y+12),fill='#447a81');txt(583,y-9,f"{v['width']:.2f}");txt(699,y-9,f"{round(94*v['joint'])} / 94")
            txt(40,470,'No method kept all three intervals within a width of four on even one field timestamp.',18)
        else:
            txt(40,144,'Public transfer: all detectors miss vehicles together',22);txt(45,190,'Camera collection',15);txt(279,190,'Natural input',15);txt(604,190,'Simulated 30% thinning',15)
            for kidx,k in enumerate(('cnr','pklot','epfl','ndis')):
                y=240+43*kidx;txt(48,y-7,k.upper(),18)
                for mode,x,color in [('natural',279,'#447a81'),('thinned',604,'#a65b35')]:
                    hit=j['public'][mode][k]['K']['coverage'];d.rectangle((x,y,x+int(165*hit),y+13),fill=color);txt(x+182,y-7,f"{100*hit:.1f}%")
            txt(40,470,'Detection-count stress, not degraded video. EPFL labels cover a scoped subset.',18)
        txt(41,510,'Prior local data, not an independent site or verification of individual vehicle locations.',15,'#53646a')
        if i==160:im.save(OUT/'QRC01.png')
        enc.stdin.write(im.tobytes())
    enc.stdin.close();assert not enc.wait()
if __name__=='__main__':main()
