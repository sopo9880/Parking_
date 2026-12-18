from pathlib import Path
import subprocess,math
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/adaptive-row-sampling'
def main():
 f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (15,17,19,23,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'ARS01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102631');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#eef4e8'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(30,18,"ARS01 | More rows for distant cars?",30);tx(32,70,"Same frame dimensions and detector call per arm. No region is cut away.",17,'#9fcbbe')
    tx(32,128,'Where rows are spent',23)
    for col,beta in [(0,0),(1,1.3)]:
        left=45+col*157;d.rectangle([left,193,left+117,338],outline='#78979f',width=2)
        for yy in range(13):
            u=yy/12;v=u if beta==0 else -math.log1p(u*math.expm1(-beta))/beta;h=193+145*v;d.line((left,h,left+117,h),fill='#e4bb79' if yy==(i//12)%13 else '#75959e',width=2)
    tx(40,360,'Uniform      Top-heavy',19,'#add1c0')
    for j,(label,value) in enumerate([["Small hits: unwarped","8 / 407"],["Small hits: adaptive","9 / 407"],["Small hits: fixed top","12 / 407"],["New / lost with adaptive","44 / 41"],["Criteria passed","0 / 6"]]):
        tx(440,145+58*j,label,19);tx(750,142+58*j,value,23,'#9cdbc4')
    tx(32,461,"Vertical resampling changes apparent shape, not only the number of available samples.",17,'#e8c8a7');tx(32,499,'Synthetic illustration. Measurements at right use the public evaluation described in the report.',15,'#b4c6c9')
    if i==122:im.save(O/'ARS01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

