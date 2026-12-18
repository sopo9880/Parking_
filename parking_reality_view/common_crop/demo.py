from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/common-crop'
def main():
 data=json.loads((O/'summary.json').read_bytes());z=data['total'];font=next(Path(a) for a in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(a).exists());fs={i:ImageFont.truetype(str(font),i) for i in (16,19,22,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'CVC01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102831');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#edf4ed'):d.text((x,y),s,font=fs[n],fill=c)
    tx(30,23,'CVC01  |  Same pixels first, or count first?',30);tx(32,82,'Natural image pairs  |  location accuracy and signed change are different targets',22,'#9fd9be');tx(32,156,'Input');tx(420,156,'Exact change');tx(620,156,'MAE');tx(760,156,'Location F1');
    for j,(k,n) in enumerate([('K','Observe full, then filter'),('C','Shared crop first'),('P','Shared crop on padded canvas')]):
        q=z[k];y=217+58*j;tx(32,y,n);tx(428,y,f'{q["exact"]} / {q["n"]}');tx(620,y,f'{q["err"]/q["n"]:.2f}');tx(770,y,f'{100*data["f1"][k]:.2f}%')
    h=20+int(9*(1+__import__('math').sin(i/30)));d.rectangle((45,420,430,420+h),outline='#79c6ac',width=2);d.rectangle((140,420,526,420+h),outline='#e2ba82',width=2);tx(555,420,'Overlap only; no facility entry/exit count.',16,'#c5d6d8');tx(32,473,'Only aggregate evidence and schematic graphics. No vehicle identities.',16,'#c2d6d6');d.rectangle((30,518,30+int(900*(i+1)/200),523),fill='#86cfb1');
    if i==125:im.save(O/'CVC01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert not pr.wait()
if __name__=='__main__':main()

