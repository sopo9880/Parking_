from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/panel-set-guard'
def main():
 d=json.loads((O/'measurements.json').read_bytes())['by'];f=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());fonts={i:ImageFont.truetype(str(f),i) for i in (16,19,24,30)};p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'PSG01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    arm='NDUR'[i//50];im=Image.new('RGB',(960,540),'#152836');v=ImageDraw.Draw(im)
    def txt(x,y,s,n=19,c='#eaf3ef'):v.text((x,y),s,font=fonts[n],fill=c)
    txt(30,20,'PSG01  |  An empty slot is also an answer',30);txt(30,85,dict(N='Three original panels, permuted inputs',D='One stream replaced by a second view of another slot',U='One stream replaced by an outside view',R='The right scene, replayed from an old image')[arm],24,'#9de0c7');txt(31,144,'124 image packets per condition. Historical archive + controlled substitutions.')
    txt(36,207,'Policy');txt(468,207,'Assigned');txt(623,207,'Wrong');txt(733,207,'Absent slots filled')
    for j,(k,n) in enumerate((('F','Force three slots'),('L','Label independently'),('G','Reject collisions, leave gaps'),('E','Fill last slot by elimination'))):
        z=d[arm][k];y=256+42*j;txt(35,y,n);txt(486,y,str(z['answered']));txt(633,y,str(z['wrong']),19,'#efb59f');txt(790,y,str(z['absent']))
    txt(30,471,'Aggregate diagram only. Archive panel position is not live camera authentication.',16,'#c4d6d5')
    if i==120:im.save(O/'PSG01.png')
    p.stdin.write(im.tobytes())
 p.stdin.close();assert not p.wait()
if __name__=='__main__':main()

