import json,subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/stable-landmark'
def main():
 tab=json.loads((O/'summary.json').read_bytes())['by'];fpath=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());f={n:ImageFont.truetype(str(fpath),n) for n in [16,20,22,29]};proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'SLK01.mp4')],stdin=subprocess.PIPE)
 for j in range(200):
    im=Image.new('RGB',(960,540),'#202e35');d=ImageDraw.Draw(im)
    def text(x,y,s,n=20,c='#f3f2e8'):d.text((x,y),s,font=f[n],fill=c)
    text(34,24,'SLK01   |   Which landmarks stay put across parking changes?',29);text(34,76,'Learn sixteen locations from earlier images, then try matching newly observed patches.',20)
    for r in range(4):
        for c in range(4):
            x=50+c*91;y=178+r*49;d.rectangle((x,y,x+78,y+38),outline='#517078',width=1);off=(c*3+r*7)%16;d.ellipse((x+16+off,y+7,x+23+off,y+14),fill='#6ddac7');off2=(j//4+c+r*2)%20;d.rectangle((x+36+off2,y+16,x+52+off2,y+25),fill='#cfab72')
    st='CNR' if j<100 else 'PKLot';text(472,143,st+' | cars move separately',22);text(472,182,'Within two pixels / all cases',16,'#a8cdc5')
    for k,lab,y in [('U','16 evenly spaced',230),('T','16 high contrast',274),('S','16 stable over setup',318),('A','All 96 candidates',362)]:
        z=[tab[st][a][k] for a in 'FB'];text(472,y,lab);text(807,y,str(sum(v['ok'] for v in z))+'/'+str(sum(v['count'] for v in z)),22,'#84debe')
    text(34,440,'This is a synthetic diagram, not footage or a stored landmark map.');text(34,487,'Image shift is not vehicle identity, camera pose or field deployment accuracy.',16,'#a8cdc5')
    if j==125:im.save(O/'SLK01.png')
    proc.stdin.write(im.tobytes())
 proc.stdin.close();assert not proc.wait()
if __name__=='__main__':main()

