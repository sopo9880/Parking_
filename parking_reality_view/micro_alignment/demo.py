from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/micro-alignment'
def main():
 data=json.loads((O/'measurements.json').read_bytes());font=next(Path(a) for a in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(a).exists());fs={i:ImageFont.truetype(str(font),i) for i in (16,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'MJA01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    k='train' if i<100 else 'validation';z=data['sim'][k];im=Image.new('RGB',(960,540),'#0f2933');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef2eb'):d.text((x,y),s,font=fs[n],fill=c)
    tx(30,24,'MJA01  |  Must four parts agree before alignment?',30);tx(30,90,'NDIS '+k+'  |  controlled translation and split-view counterexample',23,'#9edcc2');tx(30,157,'Rule');tx(275,157,'Correct shift');tx(450,157,'Correct focus tiles');tx(715,157,'Split-view accepts');
    for j,(a,n) in enumerate([('Z','No shift'),('P','Pooled shift'),('V','Four-way agreement')]):
        t=z['tab'];y=222+60*j;tx(30,y,n);tx(280,y,f'{t["G"][a]["shift_hit"]} / {z["n"]}');tx(455,y,f'{t["G"][a]["correct_tiles"]} / {4*z["n"]}');tx(720,y,f'{t["L"][a]["yes"]} / {z["n"]}')
    tx(30,438,'A withheld answer earns no correct tile in this study.',16,'#f3c2a2');tx(30,474,'Natural EPFL pairs test an injected offset, not absolute real camera motion.',16,'#bed5d7');d.rectangle((30,518,30+int(900*(i+1)/200),523),fill='#76cbb3');
    if i==126:im.save(O/'MJA01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert not pr.wait()
if __name__=='__main__':main()

