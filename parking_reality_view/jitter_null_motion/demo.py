from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess,json
OUT=Path(__file__).resolve().parents[1]/'reports/jitter-null-motion'
def main():
 z=json.loads((OUT/'summary.json').read_bytes())['by'];fp=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());fs={i:ImageFont.truetype(str(fp),i) for i in (15,18,22,31)}
 ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'JNM01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102e34');d=ImageDraw.Draw(im)
    def txt(x,y,s,n=18,c='#edf6ea'):d.text((x,y),s,font=fs[n],fill=c)
    txt(37,24,'JNM01    |    Separate position jitter from motion',31);txt(38,82,'Same two-second endpoint forecast; only the evidence required before issuing it changes.')
    mode='N' if i<100 else 'S';a=z[mode];txt(38,141,'Reference condition: '+('basic simulated sensor' if mode=='N' else 'increased noise and missing observations'),22,'#9ad4c5')
    txt(38,199,'Rule');txt(294,199,'False motion / slow cases');txt(584,199,'Precision');txt(777,199,'Recall')
    for j,(k,label) in enumerate([('U','No gate'),('F','Five pixel gate'),('I','Independent noise'),('C','Correlated noise'),('Q','Equal report budget')]):
        v=a[k];y=251+j*36;txt(38,y-8,label);txt(347,y-8,f"{100*v['fp']:.2f}%");txt(592,y-8,f"{100*v['prec']:.1f}%");txt(779,y-8,f"{100*v['rec']:.1f}%")
    txt(38,460,'Real camera observations were checked separately; actual false alarms were not labeled.',18);txt(38,507,'Public benchmark: same labeled vehicle trajectories. Diagram contains no original footage.',15,'#9ad4c5')
    if i==125:im.save(OUT/'JNM01.png')
    ff.stdin.write(im.tobytes())
 ff.stdin.close();assert not ff.wait()
if __name__=='__main__':main()
