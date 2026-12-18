from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/regional-focus'
def main():
 data=json.loads((O/'measurements.json').read_bytes())['by'];font=next(Path(a) for a in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(a).exists());fs={i:ImageFont.truetype(str(font),i) for i in (16,18,22,31)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'RFQ01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    tag='CNR' if i<100 else 'UFPR05';q=data[tag];im=Image.new('RGB',(960,540),'#102633');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=18,c='#e7f1ed'):d.text((x,y),s,font=fs[n],fill=c)
    tx(28,20,'RFQ01  |  Did local blur hide a vehicle?',31);tx(30,81,tag+'  /  synthetic half-image blur; label-matched detector losses',22,'#a8dabc');tx(32,154,'Quality warning');tx(370,154,'Blurred tiles');tx(570,154,'Untouched tiles');tx(762,154,'Lost hits flagged');
    for j,(k,n) in enumerate([('W','Whole-view ratio'),('A','Local edge energy'),('R','Local frequency ratio')]):
        s=q['alert'][k]['B'];y=218+68*j;tx(32,y,n);tx(375,y,f'{s["tp"]} / {s["tp"]+s["fn"]}');tx(571,y,f'{s["fp"]} / {s["tn"]+s["fp"]}');tx(768,y,f'{s["caught"]} / {q["lost"]}')
    tx(32,434,'Warnings are not vehicle deletions. Controlled image degradation is not a field failure rate.',16,'#b7ccd3');tx(32,470,'Original photographs, object-level coordinates and model weights are not shown.',16,'#b7ccd3');d.rectangle((30,520,30+int(900*(i+1)/200),523),fill='#80d1b2');
    if i==135:im.save(O/'RFQ01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert not pr.wait()
if __name__=='__main__':main()

