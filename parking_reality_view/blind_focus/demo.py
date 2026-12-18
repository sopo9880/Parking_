from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/blind-focus'
def main():
 data=json.loads((O/'measurements.json').read_bytes())['groups'];font=next(Path(a) for a in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(a).exists());fs={i:ImageFont.truetype(str(font),i) for i in (16,18,22,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'BCF01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    g='train' if i<100 else 'validation';z=data[g];im=Image.new('RGB',(960,540),'#122832');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=18,c='#edf5ee'):d.text((x,y),s,font=fs[n],fill=c)
    tx(30,22,'BCF01  |  Blind focus checks without an earlier frame',30);tx(30,85,'NDIS '+g+'  |  '+str(z['n'])+' photographs, synthetic regional blur',22,'#a8ddc3');tx(32,155,'Rule');tx(297,155,'Clean alerts');tx(484,155,'Blurred hits');tx(689,155,'Blur + noise hits');
    for j,(k,n) in enumerate([('E','Edge energy'),('Q','Frequency ratio'),('M','Median + ratio')]):
        v=z['t'];y=217+64*j;tx(32,y,n);tx(300,y,f'{v["N"][k]["fp"]} / {4*z["n"]}');tx(490,y,f'{v["B"][k]["tp"]} / {2*z["n"]}');tx(692,y,f'{v["X"][k]["tp"]} / {2*z["n"]}')
    tx(32,435,'A left-right comparison can never warn about all four tiles at once.',18,'#f0bd9e');tx(32,473,'Aggregate outcomes only. No field failure labels or detector accuracy are asserted.',16,'#c3d7d9');d.rectangle((30,519,30+int(900*(i+1)/200),524),fill='#7ccaab');
    if i==116:im.save(O/'BCF01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert not pr.wait()
if __name__=='__main__':main()

