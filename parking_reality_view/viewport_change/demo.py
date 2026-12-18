from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/viewport-change'
def main():
 d=json.loads((O/'summary.json').read_bytes())['total'];font=next(Path(a) for a in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(a).exists());fs={i:ImageFont.truetype(str(font),i) for i in (16,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'VCD01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    a='S' if i<100 else 'N';m=d[a];im=Image.new('RGB',(960,540),'#122a32');dr=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#edf4eb'):dr.text((x,y),s,font=fs[n],fill=c)
    tx(30,22,'VCD01  |  Did cars move, or did the view shift?',30);tx(32,84,'Static photograph, two digital viewports' if a=='S' else 'Different real frames, two digital viewports',23,'#a6dbbe');tx(32,160,'What was compared');tx(530,160,'Exact net change');tx(785,160,'Mean error');
    for j,(k,n) in enumerate([('F','All visible detections'),('K','Shared extent, known digital crop'),('A','Shared extent, automatic alignment'),('O','All visible ground-truth labels')]):
        q=m[k];y=208+48*j;tx(32,y,n);tx(538,y,f'{q["exact"]} / {q["n"]}');tx(798,y,f'{q["err"]/max(1,q["yes"]):.2f}')
    tx(32,438,'Target: net vehicle count change within the common visible part, not facility entry/exit.',16,'#edc8ac');tx(32,476,'Source photos, private coordinates and weights are not published.',16,'#bed3d4');dr.rectangle((30,518,30+int(900*(i+1)/200),522),fill='#83c9a8');
    if i==120:im.save(O/'VCD01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert not pr.wait()
if __name__=='__main__':main()

