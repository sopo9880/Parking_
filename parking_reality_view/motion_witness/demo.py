from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/motion-witness'
def main():
 r=json.loads((O/'measurements.json').read_bytes());ft=next(Path(v) for v in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(v).exists());fs={i:ImageFont.truetype(str(ft),i) for i in (16,19,24,30)};p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'BMW01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    arm='B' if i<100 else 'X';res=r['real'][arm];im=Image.new('RGB',(960,540),'#192a3a');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#edf2ed'):d.text((x,y),s,font=fs[n],fill=c)
    tx(32,22,'BMW01  |  A witness of motion, not proof of rest',30);tx(32,83,'3 cm error bound holds' if arm=='B' else 'Stress: 15 cm outlier breaks the assumed error bound',24,'#a5d6c0');tx(32,155,'Witness');tx(440,155,'True motion windows');tx(727,155,'False declarations')
    for j,(k,l) in enumerate((('E','2 endpoints, 1 pair'),('H','3 timestamps, 3 pairs'),('P','11 timestamps, 55 pairs'),('U','Ignore errors, 55 pairs'))):
        z=res[k];y=218+52*j;tx(32,y,l);tx(450,y,f'{z["tp"]:,} / {z["moving"]:,}');tx(752,y,f'{z["fp"]:,}',19,'#efb499')
    tx(32,476,'0.4 s windows, ideal metric tracks, simulated errors. No witness means unresolved.',16,'#c1d3d4')
    if i==128:im.save(O/'BMW01.png')
    p.stdin.write(im.tobytes())
 p.stdin.close();assert not p.wait()
if __name__=='__main__':main()

