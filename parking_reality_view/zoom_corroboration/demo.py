from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/zoom-corroboration'
def main():
 data=json.loads((O/'summary.json').read_bytes())['by'];ft=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());font={i:ImageFont.truetype(str(ft),i) for i in (16,19,23,29)};proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'HXC01.mp4')],stdin=subprocess.PIPE)
 for ix in range(200):
    im=Image.new('RGB',(960,540),'#1c3040');d=ImageDraw.Draw(im)
    def txt(x,y,s,n=19,c='#f0f3e9'):d.text((x,y),s,font=font[n],fill=c)
    txt(34,25,'HXC01   |   Is a second detector a useful witness?',29);txt(34,80,'Same new image. Same crop. A different model is not an independent camera.')
    st=['pucpr','ufpr04','CNR'][min(2,ix//67)];txt(35,146,st+' | extra detections after the original full view',23)
    for k,lab,y in [('A','Primary: all candidates',219),('B','Two models agree',263),('Q','Same count, ranked by primary confidence',307),('T','Fixed primary confidence >= 0.50',351),('V','Second model alone',395)]:
        z=data[st][k];txt(37,y,lab);txt(650,y,str(z['tp'])+' matches / '+str(z['add'])+' reports',19,'#88d9be')
    txt(35,483,'Held-out public photographs with vehicle annotations. Diagram only; no images or weights distributed.',16,'#acd1c4')
    if ix==100:im.save(O/'HXC01.png')
    proc.stdin.write(im.tobytes())
 proc.stdin.close();assert not proc.wait()
if __name__=='__main__':main()

