from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,subprocess
P=Path(__file__).resolve().parent;O=P.parent/'reports/zoom-hotspot'
def main():
 z=json.loads((O/'summary.json').read_bytes())['by'];font=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());f={n:ImageFont.truetype(str(font),n) for n in (16,19,23,30)};proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'HSR01.mp4')],stdin=subprocess.PIPE)
 for j in range(200):
    im=Image.new('RGB',(960,540),'#102b3f');d=ImageDraw.Draw(im)
    def t(x,y,s,n=19,c='#f3f2e9'):d.text((x,y),s,font=f[n],fill=c)
    t(34,23,'HSR01    |    Teach the camera where another look pays off',30);t(35,79,'Setup rewards count new detections, not labeled cars. Each policy later chooses one quadrant.')
    st=['pucpr','ufpr04','CNR'][min(2,j//67)];t(36,146,st+' | extra matched vehicles',23)
    for i,(k,desc) in enumerate([('B','Rotating'),('Y','Small boxes'),('D','Density'),('P','Own setup'),('X','Other camera'),('O','Ground-truth oracle')]):
        col,row=i%3,i//3;x=36+col*307;y=220+row*99;t(x,y,desc);t(x,y+30,str(z[st][k]['tp']),30,'#9adebb' if k!='O' else '#e6b86d')
    t(35,458,'The oracle chooses after seeing the labels. It is not an operational result.',19);t(35,502,'Public annotated images. Synthetic chart only; no camera-specific spatial maps are published.',16,'#a8d4cd')
    if j==34:im.save(O/'HSR01.png')
    proc.stdin.write(im.tobytes())
 proc.stdin.close();assert not proc.wait()
if __name__=='__main__':main()

