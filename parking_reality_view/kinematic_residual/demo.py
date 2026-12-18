import math,subprocess,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
OUT=Path(__file__).resolve().parents[1]/'reports/kinematic-residual'
def main():
 z=json.loads((OUT/'summary.json').read_bytes())['methods'];base=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());ft={i:ImageFont.truetype(str(base),i) for i in (15,18,22,32)}
 enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'KRF01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#f7f3e8');d=ImageDraw.Draw(im)
    def t(x,y,msg,n=18,c='#203941'):d.text((x,y),msg,font=ft[n],fill=c)
    t(34,24,'KRF01    |    Learn the error left by acceleration',32);t(36,81,'June: 1,812 anonymous training segments     /     August: 4,451 scored simulated forecasts')
    t(39,146,'Estimator',22);t(298,146,'2-second error (pixels)',22);t(661,146,'Sharp turns within 20°',22)
    for j,(k,name) in enumerate([('C','Constant velocity'),('A','Acceleration'),('R','Linear correction'),('K','Kernel correction'),('M','Half blend')]):
        y=213+j*45;a=z[k];t(41,y-7,name);d.rectangle((300,y,300+round(214*a['endpoint']/8*min(1,(i+1)/24)),y+13),fill='#32847b');t(547,y-8,f"{a['endpoint']:.2f}");t(685,y-8,f"{a['nturn_hit']} / {a['turn']}")
    t(35,460,'Errors are averaged equally by clip. Turn counts are pooled and represent 153 cases.',18);t(35,501,'No road map or original camera footage. Distances are image pixels, not metres.',15,'#506a68')
    if i==80:im.save(OUT/'KRF01.png')
    enc.stdin.write(im.tobytes())
 enc.stdin.close();assert enc.wait()==0
if __name__=='__main__':main()
