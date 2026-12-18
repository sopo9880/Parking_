from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/view-discovery'
def main():
 rs=json.loads((O/'measurements.json').read_bytes())['cases'];ft=next(Path(v) for v in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(v).exists());fs={i:ImageFont.truetype(str(ft),i) for i in (16,19,24,30)};proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'UVD01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    b=[r for r in rs if r['case']=='three'][min(2,i//67)];im=Image.new('RGB',(960,540),'#16293b');d=ImageDraw.Draw(im)
    def tx(x,y,t,n=19,c='#ecf2ef'):d.text((x,y),t,font=fs[n],fill=c)
    tx(35,23,'UVD01  |  Discover camera views without slot names',30);tx(35,92,b['tag']+'  |  36 setup images, real source count hidden from graph methods',24,'#9fd6ca');tx(35,171,'Method');tx(460,171,'Groups');tx(586,171,'Correct pairs');tx(774,171,'False pairs')
    for j,(m,label) in enumerate((('F','Force 3 brightness clusters'),('G','Local-feature connections'),('T','Triangle-supported connections'))):
        z=b['methods'][m];y=235+65*j;tx(35,y,label);tx(475,y,str(z['groups']));tx(590,y,f'{z["correct"]} / {z["truth"]}');tx(805,y,str(z['false']),19,'#e9b7a4')
    tx(35,477,'Anonymous aggregate diagram. A cluster means a recurring view, not a verified physical device.',16,'#c0d1d5');
    if i==120:im.save(O/'UVD01.png')
    proc.stdin.write(im.tobytes())
 proc.stdin.close();assert not proc.wait()
if __name__=='__main__':main()

