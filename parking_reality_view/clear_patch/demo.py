from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/clear-patch'
def main():
 rr=json.loads((O/'summary.json').read_bytes())['by'];fpath=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());f={n:ImageFont.truetype(str(fpath),n) for n in [15,18,21,29]};proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'VFL01.mp4')],stdin=subprocess.PIPE)
 for j in range(200):
    im=Image.new('RGB',(960,540),'#152e36');d=ImageDraw.Draw(im)
    def t(x,y,s,n=18,c='#f4f4e8'):d.text((x,y),s,font=f[n],fill=c)
    t(36,25,'VFL01   |   Do selected landmarks actually avoid cars?',29);t(36,81,'Benchmark photographs are scored against annotated native vehicle silhouettes.')
    st='CNR' if j<100 else 'PKLot';t(38,139,st+' / matched annotated areas only',21);t(39,199,'Selection method');t(367,199,'Coverage');t(525,199,'Car intrusion / replies');t(755,199,'Useful / all regions')
    for k,l,y in [('S','Stable appearance',245),('V','Earlier mask history',284),('C','Current mask only',323),('H','Current + history',362),('R','With selective refusal',401)]:
        r=rr[st][k];t(39,y,l);t(372,y,f"{100*r['yes']/r['rows']:.1f}%");t(564,y,f"{100*r['bad']/max(r['yes'],1):.1f}%");t(803,y,f"{100*r['good']/r['rows']:.1f}%",18,'#8ddfc2')
    t(36,477,'No car overlap does not prove a wall, a fixed object, or the accuracy of camera registration.',15,'#9ec9c4')
    if j==120:im.save(O/'VFL01.png')
    proc.stdin.write(im.tobytes())
 proc.stdin.close();assert not proc.wait()
if __name__=='__main__':main()

