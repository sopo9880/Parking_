from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/burst-focus'
def main():
 data=json.loads((O/'summary.json').read_bytes())['rates'];font=next(Path(a) for a in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(a).exists());fs={i:ImageFont.truetype(str(font),i) for i in (16,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'TFO01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    sel='train' if i<100 else 'validation';d0=data[sel];im=Image.new('RGB',(960,540),'#0f2632');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef2ea'):d.text((x,y),s,font=fs[n],fill=c)
    tx(30,20,'TFO01  |  Does fine detail repeat in the next exposure?',30);tx(32,82,'NDIS '+sel+'  |  balanced accuracy on simulated noisy pairs',23,'#a8ddbc');tx(32,157,'Observations');tx(411,157,'One frame');tx(580,157,'Average');tx(745,157,'Cross-power')
    for j,(a,n) in enumerate([('I','Independent noise'),('F','Repeated noise and image'),('J','One-pixel content shift'),('O','No added noise')]):
        y=211+46*j;tx(32,y,n);[tx(x,y,f'{100*d0[a][k]["ba"]:.1f}%') for x,k in [(411,'S'),(580,'A'),(745,'C')]]
    tx(32,443,'Two files do not establish two independent exposures or camera alignment.',16,'#f0c0a0');tx(32,474,'Published material contains aggregates and graphics only. No field camera states.',16,'#bfd2d6');d.rectangle((30,518,30+int(900*(i+1)/200),522),fill='#86ccaf');
    if i==125:im.save(O/'TFO01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert not pr.wait()
if __name__=='__main__':main()

