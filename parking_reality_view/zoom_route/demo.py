import json,subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/zoom-route'
def main():
 q=json.loads((O/'summary.json').read_bytes())['by'];fpath=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());f={i:ImageFont.truetype(str(fpath),i) for i in (15,19,23,30)};proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'ZRO01.mp4')],stdin=subprocess.PIPE)
 for j in range(200):
    im=Image.new('RGB',(960,540),'#162c3d');d=ImageDraw.Draw(im)
    def t(x,y,s,n=19,c='#f0f3e7'):d.text((x,y),s,font=f[n],fill=c)
    t(36,24,'ZRO01   |   One extra look: where should the detector zoom?',30);t(36,82,'Each routing policy gets one native image crop. Only matched new vehicle boxes count.')
    for r in range(9):
        for c in range(16):
            x=40+c*23;y=177+r*23;col='#337a78' if 4<=c<=10 and 1<=r<=5 else '#2b4353';d.rectangle((x,y,x+21,y+21),fill=col)
    x=41+min(89,j%100);y=177+22;d.rectangle((x,y,x+182,y+102),outline='#ffd88b',width=3);t(42,406,'Illustrative crop, not a real parking site',15)
    st=['pucpr','ufpr04','CNR','day','night'][j//40];t(468,146,st+' | newly matched cars',23)
    for k,label,y in [('B','Rotate quadrant',201),('Y','Small existing boxes',245),('D','Residual quadrant',289),('W','Residual sliding window',333),('F','Reference: all four crops',377)]:
        t(468,y,label);t(831,y,str(q[st][k]['tp']),23,'#8ce1cc')
    t(36,475,'Public annotated photos; no original footage or weights are included. GPU timing excludes the base detector.',15,'#a9d1cb')
    if j==25:im.save(O/'ZRO01.png')
    proc.stdin.write(im.tobytes())
 proc.stdin.close();assert not proc.wait()
if __name__=='__main__':main()

