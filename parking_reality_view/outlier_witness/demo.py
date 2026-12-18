from pathlib import Path
import json,subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/outlier-witness'
def main():
 r=json.loads((O/'measurements.json').read_bytes())['pooled'];font=next(Path(a) for a in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(a).exists());fs={i:ImageFont.truetype(str(font),i) for i in (17,20,24,32)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'OWG01.mp4')],stdin=subprocess.PIPE)
 for frame in range(200):
    idx=min(frame//67,2);arm=('B','S','T')[idx];im=Image.new('RGB',(960,540),'#112a34');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=20,col='#edf2ec'):d.text((x,y),s,font=fs[n],fill=col)
    tx(30,22,'OWG01  |  Can one bad coordinate explain it?',32);tx(32,91,('No gross errors','One corrupted timestamp per window','Two corrupted timestamps per window')[idx],24,'#a2ddbb');tx(32,155,'Evidence rule');tx(575,155,'Motion hits');tx(780,155,'False alarms')
    for j,(k,title) in enumerate([('P','Any contradictory pair'),('N','Two pairs, shared endpoint allowed'),('D','Two pairs without a shared endpoint'),('C','One deletion cannot erase all evidence')]):
        y=202+49*j;tx(32,y,title);tx(575,y,f'{r[arm][k]["tp"]:,}');tx(780,y,f'{r[arm][k]["fp"]:,}',20,'#fac3a6')
    tx(30,445,'221,305 windows: 59,248 with motion, 162,057 slow by the numerical reference.',17,'#b8cdd1');tx(30,475,'Simulated corruption on public trajectories. No field localization or parking labels.',17,'#b8cdd1');d.rectangle((30,519,30+int(900*(frame+1)/200),523),fill='#66bf9c');
    if frame==100:im.save(O/'OWG01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert not pr.wait()
if __name__=='__main__':main()

