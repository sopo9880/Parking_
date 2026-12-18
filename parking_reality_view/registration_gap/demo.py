from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/registration-gap'
def main():
 r=json.loads((O/'measurements.json').read_bytes());f=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());fonts={i:ImageFont.truetype(str(f),i) for i in (17,20,24,30)};p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'RGD01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    g='setup' if i<100 else 'later';z=r['counts'][g];im=Image.new('RGB',(960,540),'#192738');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=20,c='#e8eeee'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,20,'RGD01  |  Better features or better image alignment?',30);tx(30,87,'Two commissioning photographs' if i<100 else 'Reference versus later-day query photograph',24,'#98d4c0');tx(35,157,'Rule');tx(452,157,'Same source: accepted');tx(730,157,'Different: accepted')
    for j,(k,l) in enumerate((('O','ORB, fixed window'),('S','SIFT, same window'),('I','SIFT, identity <= 3px'),('A','SIFT, fitted transform <= 3px'))):
        y=220+j*51;tx(35,y,l);tx(490,y,str(z['pos'][k])+' / '+str(z['pos']['n']));tx(770,y,str(z['neg'][k])+' / '+str(z['neg']['n']),20,'#efba99')
    tx(30,480,'Natural camera motion has no ground truth here. Only synthetic shifts have known displacement.',17,'#bcd2d3');
    if i==115:im.save(O/'RGD01.png')
    p.stdin.write(im.tobytes())
 p.stdin.close();assert not p.wait()
if __name__=='__main__':main()

